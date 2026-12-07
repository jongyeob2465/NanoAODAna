// NanoAOd branch defination (https://cms-nanoaod-integration.web.cern.ch/autoDoc/)

#define MyAnalysis_cxx
#include "MyAnalysis.h"
#include <TChain.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <TVector3.h>
#include <TVectorF.h>
#include <TMatrixF.h>
#include <TEfficiency.h>
#include <ROOT/RVec.hxx>
#include <string>

struct DNNModel {
   TMatrixF W1, W2, W3, W4;
   TVectorF b1, b2, b3, b4;
   TVectorF MEAN, STD;
};

DNNModel loadDNNModel(const char* path)
{
   TFile wf(path);

   auto M = [&](const char* name) { return *(TMatrixF*)wf.Get(name); };
   auto V = [&](const char* name) { return *(TVectorF*)wf.Get(name); };
   DNNModel m{ M("W1"), M("W2"), M("W3"), M("W4"),        // weight
               V("b1"), V("b2"), V("b3"), V("b4"),        // bias
               V("mean"), V("std") };
   wf.Close();
   return m;
}

// DNN score calcualtion
float getDNNscore(TMatrixF W1, TMatrixF W2, TMatrixF W3, TMatrixF W4, TVectorF b1, TVectorF b2, TVectorF b3, TVectorF b4, TVectorF MEAN, TVectorF STD, float lead_pho_pt, float lead_pho_sMajor, float lead_pho_sMinor, float lead_pho_r9, float lead_pho_full5x5SigmaIetaIeta, float lead_pho_ecalPFClusterIso, float lead_pho_hcalPFClusterIso, float lead_pho_trkSumPtHollowConeDR03, float &score){
   // first, divide the isol ation variables by the photon pt
   float ecalPFClusterIso = lead_pho_ecalPFClusterIso / lead_pho_pt;
   float hcalPFClusterIso = lead_pho_hcalPFClusterIso / lead_pho_pt;
   float trkSumPtHollowConeDR03 = lead_pho_trkSumPtHollowConeDR03 / lead_pho_pt;

   // input vector, the order of the input variables should match the order in the training
   std::vector<float> input = {ecalPFClusterIso, hcalPFClusterIso, trkSumPtHollowConeDR03, lead_pho_r9, lead_pho_full5x5SigmaIetaIeta, lead_pho_sMajor, lead_pho_sMinor};
   TVectorF x(7);
   for (int j = 0; j < 7; j++) {
      if (!std::isfinite(input[j])) { score = -1; return -1; }
      x[j] = (input[j] - MEAN[j]) / STD[j];
   }

   // DNN calculation 
   TVectorF h1 = W1 * x;   h1 += b1;
   for (int k = 0; k < h1.GetNrows(); k++) h1[k] = std::max(0.f, h1[k]);
   TVectorF h2 = W2 * h1;  h2 += b2;
   for (int k = 0; k < h2.GetNrows(); k++) h2[k] = std::max(0.f, h2[k]); 
   TVectorF h3 = W3 * h2;  h3 += b3; 
   for (int k = 0; k < h3.GetNrows(); k++) h3[k] = std::max(0.f, h3[k]); 
   TVectorF z  = W4 * h3;  z  += b4;
   score = 1.f / (1.f + std::exp(-z[0]));
   return score;
}

void intersectPoint(double x0, double y0, double z0, double px, double py, double pz, double R,
                      double& X, double& Y, double& Z)
{
   X = Y = Z = 0.;
   double disc = px*px*py*py*R*R + py*py*py*py*R*R - py*py*py*py*x0*x0 + 2.0*px*py*py*py*x0*y0 - px*px*py*py*y0*y0;
   if (!(disc > 0.0)) return;
   double sq = sqrt(disc) / (px*px + py*py);
   double base = (-px*py*x0 + px*px*y0) / (px*px + py*py);
   double y1 = base - sq, x1 = x0 + (px/py)*(y1 - y0), z1 = z0 + (pz/py)*(y1 - y0);
   double y2 = base + sq, x2 = x0 + (px/py)*(y2 - y0), z2 = z0 + (pz/py)*(y2 - y0);
   if ((z1 - z0)*pz > 0.0)      { X = x1; Y = y1; Z = z1; }
   else if ((z2 - z0)*pz > 0.0) { X = x2; Y = y2; Z = z2; }
}

const double EB_R = 129.7;
TVector3 genSeed(double pt, double eta, double phi, double vx, double vy, double vz)
{
   TVector3 dir;
   dir.SetPtEtaPhi(pt, eta, phi);
   dir = dir.Unit();
   double X, Y, Z;
   intersectPoint(vx, vy, vz, dir.X(), dir.Y(), dir.Z(), EB_R, X, Y, Z);
   return TVector3(X, Y, Z);
}

// Main loop
void MyAnalysis::Loop(const char* outName)
{
   if (fChain == 0) return;

   // bring only the branches i use
   fChain->SetBranchStatus("*", 0);
   for (const char* b : {"HLT_Photon60_R9Id90_CaloIdL_IsoL_DisplacedIdL_PFHT350", "GenPart_*","pho_*", "nGenPart", "npho", "nJet", "Jet_*", "Flag_*"}) {
      fChain->SetBranchStatus(b, 1);
   }

   // call the DNN model
   DNNModel dnn = loadDNNModel("/u/user/cykim2465/work/Run2/DelayedPhotonID/gpu_handoff_v7/lead_C_noEM_noHT40to70/output/weight.root");   // KPS 모델 (WP 0.186)

   TFile* fout = new TFile(outName, "recreate");
   TTree* outTree = new TTree("tree","tree");

   // leading photon kinematics and ID variables
   float lead_pho_pt, lead_pho_eta, lead_pho_phi;
   float lead_pho_sMajor, lead_pho_sMinor, lead_pho_r9, lead_pho_full5x5SigmaIetaIeta;
   float lead_pho_ecalPFClusterIso, lead_pho_hcalPFClusterIso, lead_pho_trkSumPtHollowConeDR03;
   int   lead_pho_isOOT;
   float lead_pho_dnn_score;
   float pho1isDelayedPhoton, R1, pho1_genVtxZ ;

   outTree->Branch("lead_pho_pt",  &lead_pho_pt);
   outTree->Branch("lead_pho_eta", &lead_pho_eta);
   outTree->Branch("lead_pho_phi", &lead_pho_phi);
   outTree->Branch("lead_pho_sMajor", &lead_pho_sMajor);
   outTree->Branch("lead_pho_sMinor", &lead_pho_sMinor);
   outTree->Branch("lead_pho_r9",     &lead_pho_r9);
   outTree->Branch("lead_pho_full5x5SigmaIetaIeta",   &lead_pho_full5x5SigmaIetaIeta);
   outTree->Branch("lead_pho_ecalPFClusterIso",       &lead_pho_ecalPFClusterIso);
   outTree->Branch("lead_pho_hcalPFClusterIso",       &lead_pho_hcalPFClusterIso);
   outTree->Branch("lead_pho_trkSumPtHollowConeDR03", &lead_pho_trkSumPtHollowConeDR03);
   outTree->Branch("lead_pho_isOOT",  &lead_pho_isOOT);
   outTree->Branch("lead_pho_dnn_score", &lead_pho_dnn_score);
   outTree->Branch("pho1isDelayedPhoton", &pho1isDelayedPhoton);
   outTree->Branch("R1", &R1);
   outTree->Branch("pho1_genVtxZ", &pho1_genVtxZ);

   Long64_t nentries = fChain->GetEntries();

   const float HT_MIN = 400;
   const int NJ_MIN = 2;   
   float deno_count = 0;
   float nemo_count = 0;
   
   TEfficiency* eff_pt = new TEfficiency("eff_pt", ";Leading photon p_{T} [GeV];ID efficiency", 20, 0, 1000);
   TEfficiency* eff_R  = new TEfficiency("eff_R", ";Gen photon production R [cm];ID efficiency", 13, 0, 130);

   float HT;
   int nJets;

   // Event Loop Start
   for (Long64_t jentry=0; jentry<nentries;jentry++) {
      Long64_t ientry = LoadTree(jentry);
      if (ientry < 0) break;
      fChain->GetEntry(jentry);
   
      // Event selection

      // 1. Met filter
      if (!(Flag_goodVertices && Flag_globalSuperTightHalo2016Filter && Flag_EcalDeadCellTriggerPrimitiveFilter
         && Flag_BadPFMuonFilter && Flag_BadPFMuonDzFilter && Flag_hfNoisyHitsFilter
         && Flag_ecalBadCalibFilter && Flag_eeBadScFilter)) continue;

         // 2. Trigger selection
      if (!HLT_Photon60_R9Id90_CaloIdL_IsoL_DisplacedIdL_PFHT350) continue;

      // reco photon candidates
      std::vector<int> recoPhoIdx;
      for (int i=0; i<npho; i++) {
         float ae = fabs(pho_eta[i]);
         if (pho_pt[i] < 40) continue;
         if (ae > 2.5) continue;
         if (ae > 1.4442 && ae < 1.566) continue;
         recoPhoIdx.push_back(i);
      }
      if (recoPhoIdx.empty()) continue;

      // reco photon pT sort
      std::sort(recoPhoIdx.begin(), recoPhoIdx.end(), [&](int a, int b) { return pho_pt[a] > pho_pt[b]; });

      // 3. Jet HT & nJet selection
      int nPhoHT = std::min((int)recoPhoIdx.size(), 2);   // pho1, pho2 (good photon 중 pT 1, 2 등)
      HT = 0;
      nJets = 0;
      for (int k=0; k<nPhoHT; k++) HT += pho_pt[recoPhoIdx[k]];
      for (int k=0; k<nJet; k++) {
         float aeta = fabs(Jet_eta[k]);
         // Run3 AK4 PUPPI tight jet ID recommendation (https://twiki.cern.ch/twiki/bin/viewauth/CMS/JetID13p6TeV#Recommendations_for_the_13_6_AN1)
         bool tight = (aeta <= 2.6 && Jet_neHEF[k] < 0.99 && Jet_neEmEF[k] < 0.9 && Jet_nConstituents[k] > 1
                       && Jet_chHEF[k] > 0.01 && Jet_chMultiplicity[k] > 0)
                   || (aeta > 2.6 && aeta <= 2.7 && Jet_neHEF[k] < 0.90 && Jet_neEmEF[k] < 0.99)
                   || (aeta > 2.7 && aeta <= 3.0 && Jet_neHEF[k] < 0.99)
                   || (aeta > 3.0 && Jet_neMultiplicity[k] >= 2 && Jet_neEmEF[k] < 0.4);
         if (!tight || aeta >= 3.0 || Jet_pt[k] <= 30) continue;

         bool clean = true;
         for (int p=0; p<nPhoHT; p++) {
            int ip = recoPhoIdx[p];
            float dr = ROOT::VecOps::DeltaR(Jet_eta[k], pho_eta[ip], Jet_phi[k], pho_phi[ip]);
            if (dr <= 0.3) clean = false;
         }

         if (!clean) continue;
         nJets++;
         HT += Jet_pt[k];
      }

      if (HT <= HT_MIN) continue;
      if (nJets <= NJ_MIN) continue;

      // select only leading reco photon
      int lead = recoPhoIdx[0];

      // leading photon preselection
      int i = lead;
      float pt = pho_pt[i];
      if (pt < 70) continue;
      if (fabs(pho_eta[i]) > 1.4442) continue;

      if (pho_hOverE[i] > 0.15) continue;
      if (pho_r9[i] < 0.9) continue;
      if (pho_full5x5SigmaIetaIeta[i] > 0.014) continue;

      // isolation
      if (fabs(pho_ecalPFClusterIso[i]) > 5 + 0.01*pt) continue;
      if (fabs(pho_hcalPFClusterIso[i]) > 12.5 + 0.03*pt + 3.0e-5*pt*pt) continue;
      if (fabs(pho_trkSumPtHollowConeDR03[i]) > 6 + 2.0e-3*pt) continue;

      if (pho_trackMatching[i] != 0) continue;

      lead_pho_pt = pho_pt[i];
      lead_pho_eta = pho_eta[i];
      lead_pho_phi = pho_phi[i];

      lead_pho_sMajor = pho_sMajor[i];
      lead_pho_sMinor = pho_sMinor[i];
      lead_pho_r9 = pho_r9[i];
      lead_pho_full5x5SigmaIetaIeta = pho_full5x5SigmaIetaIeta[i];

      lead_pho_ecalPFClusterIso = pho_ecalPFClusterIso[i];
      lead_pho_hcalPFClusterIso = pho_hcalPFClusterIso[i];
      lead_pho_trkSumPtHollowConeDR03 = pho_trkSumPtHollowConeDR03[i];

      lead_pho_isOOT = pho_isOOT[i];

      // calculate the photon ID score using the imported model
      lead_pho_dnn_score = getDNNscore(dnn.W1, dnn.W2, dnn.W3, dnn.W4, dnn.b1, dnn.b2, dnn.b3, dnn.b4, dnn.MEAN, dnn.STD,
         lead_pho_pt, lead_pho_sMajor, lead_pho_sMinor, lead_pho_r9,
         lead_pho_full5x5SigmaIetaIeta, lead_pho_ecalPFClusterIso,
         lead_pho_hcalPFClusterIso, lead_pho_trkSumPtHollowConeDR03,
         lead_pho_dnn_score);

      // gen reco matching used for training, from cutflow_v7.py
      pho1isDelayedPhoton = -999; R1 = -999; pho1_genVtxZ = -999;    
      std::vector<int> gIdx;
      for (int g = 0; g < nGenPart && gIdx.size() < 2; g++) {          
         int mom = GenPart_genPartIdxMother[g];
         if (GenPart_pdgId[g] == 22 && mom >= 0 && GenPart_pdgId[mom] == 1000022) gIdx.push_back(g);
      }
      if (recoPhoIdx.size() >= 2 && gIdx.size() >= 2) {
         double dR[2][2], dPt[2][2];                                
         for (int a = 0; a < 2; a++) {
            int g = gIdx[a];
            TVector3 gs = genSeed(GenPart_pt[g], GenPart_eta[g], GenPart_phi[g],
                                  GenPart_vx[g], GenPart_vy[g], GenPart_vz[g]);   
            for (int b = 0; b < 2; b++) {
               int j = recoPhoIdx[b];
               TVector3 rs(pho_seedRechitX[j], pho_seedRechitY[j], pho_seedRechitZ[j]);  
               dR[a][b]  = (gs.Perp() == 0.0) ? 999. : gs.DeltaR(rs);  // if 0 , 0, 0 return -999
               dPt[a][b] = fabs(pho_pt[j] - GenPart_pt[g]);
            }
         }
         bool one2one = dR[0][0] < dR[0][1] && dPt[0][0] < dPt[0][1];
         bool cross   = !one2one && dR[0][1] < dR[0][0] && dPt[0][1] < dPt[0][0];
         pho1isDelayedPhoton = (one2one || cross) ? 1 : 0;
         if (one2one || cross) {
            int g = gIdx[one2one ? 0 : 1];                           
            R1 = std::sqrt(GenPart_vx[g]*GenPart_vx[g] + GenPart_vy[g]*GenPart_vy[g]);
            pho1_genVtxZ = GenPart_vz[g];
         }
      }

      if (lead_pho_dnn_score >= 0 && pho1isDelayedPhoton == 1) {
         deno_count++;
         eff_pt->Fill(lead_pho_dnn_score > 0.186, lead_pho_pt);
         eff_R->Fill(lead_pho_dnn_score > 0.186, R1);
         if (lead_pho_dnn_score > 0.186) nemo_count++ ;
      }
      outTree->Fill();
   }
   fout->Write();
   fout->Close();

   cout << "N of leading photon : " << deno_count << endl;
   cout << "ID efficiency" << nemo_count / deno_count * 100 << "%" << endl;
}

// backup before strage fix
//void runMyAnalysis(const char* input = "/pnfs/knu.ac.kr/data/cms/store/user/jongyeob/EXONanoAOD/Run3/Signal/L200TeV_Ctau200cm/base_1.root", const char* output = "output.root")
//{
//   TChain* tree = new TChain("Events");
//   tree->Add(input);
//   MyAnalysis t(tree);
//   t.Loop(output);
//}

 void runMyAnalysis(const char* list = "filelists/L200TeV_Ctau200cm_xrd_ok.txt", const char* output = "output.root")
  {
     TChain* tree = new TChain("Events");

     std::ifstream fin(list);                      // txt 파일 열기

     std::string line;
     while (std::getline(fin, line)) {             // 한 줄씩 읽기
        if (line.empty() || line[0] == '#') continue;   // 빈 줄, 주석 건너뜀
        tree->Add(line.c_str());                   // 파일 하나를 chain 에 추가
     }

     MyAnalysis t(tree);
     t.Loop(output);
  }