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

// 점 (x0,y0,z0)에서 방향 (px,py,pz)로 직진하는 광자가
//       반지름 R 원통(x² + y² = R²)에 닿는 점 (X,Y,Z)를 구한다.
//       못 찾으면 X = Y = Z = 0.
void intersectPoint(double x0, double y0, double z0, double px, double py, double pz, double R,
                    double& X, double& Y, double& Z)
{
   // set X,Y,Z = 0 (return value)
   X = 0.;
   Y = 0.;
   Z = 0.;

   // define slope
   if (py == 0.0 || x0*x0 + y0*y0 >= R*R) return;
   // x = x0 + px*t, y = y0 + py*t, z = z0 + pz*t
   // let t = (y-y0)/py 
   double kx = px / py;      // x 기울기
   double kz = pz / py;      // z 기울기

   //   x 에 대해서 t 를 kx,k 이용해서 정리하면
   
   //   x = x0 + kx*(y - y0)
   //   x = x0 + kx*y - kx*y0
   //   x = (x0 - kx*y0) + kx*y
   double c = x0 - kx*y0;
   //   x = c + kx*y

   //   x² + y² = R² ECAL 원통 조건이고 x 를 위의 식으로 변환하면
   //   (c + kx*y)² + y² = R², 왼쪽 제곱항 풀면
   //   (c + kx*y)² = c² + 2*c*kx*y + kx²*y² 이고 이후 y 에 대한 2차방정식으로 정리하면
   //   (1 + kx²)*y² + (2*c*kx)*y + (c² - R²) = 0, 각 차수 항을 
   //    \_______/      \_____/      \_____/
   //        A             B            C       로 정리하면
   double A = 1.0 + kx*kx;
   double B = 2.0*c*kx;
   double C = c*c - R*R;

   // 2차방정식의 판별식 사용하면
   //   D = B^2 - 4AC
   //   D > 0  → 교점 2개
   //   D ≤ 0  → 교점 없음(또는 접함) → 종료
   double D = B*B - 4.0*A*C;
   if (!(D > 0.0)) return;

   //   y = (-B ± sqrt(D)) / (2A) 2개의 해가 생기므로
   double sqrtD = sqrt(D);
   double y1 = (-B - sqrtD) / (2.0*A);   // 작은 쪽 그리고
   double y2 = (-B + sqrtD) / (2.0*A);   // 큰 쪽 정의하고

   // 두 해 중 진행 방향(t > 0)인 것 선택
   //   t = (y - y0)/py,  생성점이 안쪽이면 두 t의 부호가 반대 → 하나만 양수
   double t1 = (y1 - y0) / py;
   double y  = (t1 > 0.0) ? y1 : y2;   // t1이 음수면 y2 쪽이 양수

   // 선택한 y 로 교점의 x, z 계산
   X = x0 + kx*(y - y0);
   Y = y;
   Z = z0 + kz*(y - y0);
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
         pho1isDelayedPhoton = ((one2one || cross) && dR[1][0] != 999.) ? 1 : 0;   // gen1 교점 실패 시 제외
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