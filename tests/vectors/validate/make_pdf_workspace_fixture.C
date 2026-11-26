// Write ws_pdf.root and ws_unread.root, the RooWorkspaces of the cards in tests/validate.rs whose processes are pdfs,
// datasets and normalisation objects (run once; the files are committed). Written with ROOT 6.34.10, the ROOT of the
// Combine v10.3.1 environment in which CombineHarvester's ValidateDatacards.py was run on those cards. Every number
// is made up.
//
// ws_pdf.root holds two workspaces. `w`:
//   x                             the observable, 4 bins of [0, 4]
//   data_obs, sig, bkg            RooDataHists with contents 10 12 9 11, 1 2 3 0.5 and 9 10 9 10 (sums 42, 6.5, 38)
//   bkg_bigUp, bkg_bigDown        bkg times 1.5 and 0.5; bkg_zeroUp all 0, bkg_zeroDown bkg times 0.5
//   sigx, sigx_norm               a RooDataHist of 1 1 1 1 and a RooRealVar 0.0005 in [0, 1]
//   sigds                         a RooDataSet of 3 entries, without weights
//   data_emb                      a RooDataHist embedded in the workspace (RooWorkspace::data does not see it)
//   sigpdf, sig2pdf, sigclip,     RooGaussians in x (mean m = 2, width s = 0.5) and
//   sigform, bkgpdf               a RooExponential (tau = -0.5)
//   sigpdf_norm                   a RooRealVar 0.0001 in [0, 0.5]
//   sig2pdf_norm, bkgpdf_norm     RooRealVars 6 in [0, 100] and 40 in [0, 100]
//   sigclip_norm                  a RooRealVar 0.0001 in [0, 0.0003]
//   sigform_norm                  a RooFormulaVar, 2 * alpha (alpha a RooRealVar 1.5 in [0, 5])
//   sigvar                        a RooRealVar 3 in [0, 10]
//   sigfun                        a RooFormulaVar of x, 0.00025 + 0 * x
//   cat                           a RooCategory
// and `wsys`: bkg (doubled: 18 20 18 20), bkg_bigUp and bkg_bigDown as in `w`.
//
// ws_unread.root holds `w` with data_obs, sig, bkg and alpha as above and a RooRealVar y whose default binning is a
// RooParamBinning, which ROOT reads and hep-root does not.
//
//   cd <scratch dir> && root -l -b -q <repo>/tests/vectors/validate/make_pdf_workspace_fixture.C \
//     && mv ws_pdf.root ws_unread.root <repo>/tests/vectors/validate/
#include <string>
#include <vector>

#include "RooArgList.h"
#include "RooCategory.h"
#include "RooDataHist.h"
#include "RooDataSet.h"
#include "RooExponential.h"
#include "RooFormulaVar.h"
#include "RooGaussian.h"
#include "RooParamBinning.h"
#include "RooRealVar.h"
#include "RooWorkspace.h"
#include "TFile.h"
#include "TH1F.h"

void make_pdf_workspace_fixture() {
  RooRealVar x("x", "x", 0.0, 4.0);
  x.setBins(4);
  auto put = [&](RooWorkspace &w, const char *name, std::vector<double> c, bool embedded = false) {
    TH1F h((std::string("h_") + name).c_str(), "", 4, 0, 4);
    for (size_t i = 0; i < c.size(); ++i) h.SetBinContent(i + 1, c[i]);
    RooDataHist d(name, name, RooArgList(x), &h);
    if (embedded) {
      w.import(d, RooFit::Embedded());
    } else {
      w.import(d);
    }
  };
  std::vector<double> bkg{9, 10, 9, 10};
  auto times = [](std::vector<double> c, double k) {
    for (auto &v : c) v *= k;
    return c;
  };

  RooWorkspace w("w", "w");
  put(w, "data_obs", {10, 12, 9, 11});
  put(w, "sig", {1, 2, 3, 0.5});
  put(w, "bkg", bkg);
  put(w, "bkg_bigUp", times(bkg, 1.5));
  put(w, "bkg_bigDown", times(bkg, 0.5));
  put(w, "bkg_zeroUp", {0, 0, 0, 0});
  put(w, "bkg_zeroDown", times(bkg, 0.5));
  put(w, "sigx", {1, 1, 1, 1});
  put(w, "data_emb", {5, 5, 5, 5}, true);
  RooDataSet ds("sigds", "sigds", RooArgSet(x));
  for (double v : {0.5, 1.5, 2.5}) {
    x.setVal(v);
    ds.add(RooArgSet(x));
  }
  w.import(ds);
  RooRealVar m("m", "m", 2.0, 0.0, 4.0), s("s", "s", 0.5, 0.1, 2.0), tau("tau", "tau", -0.5, -2.0, 0.0);
  RooGaussian sigpdf("sigpdf", "", x, m, s), sig2pdf("sig2pdf", "", x, m, s), sigclip("sigclip", "", x, m, s), sigform("sigform", "", x, m, s);
  RooExponential bkgpdf("bkgpdf", "", x, tau);
  for (RooAbsPdf *p : std::vector<RooAbsPdf *>{&sigpdf, &sig2pdf, &sigclip, &sigform, &bkgpdf}) w.import(*p, RooFit::RecycleConflictNodes());
  RooRealVar sigx_norm("sigx_norm", "sigx_norm", 0.0005, 0.0, 1.0), sigpdf_norm("sigpdf_norm", "sigpdf_norm", 0.0001, 0.0, 0.5),
      sig2pdf_norm("sig2pdf_norm", "sig2pdf_norm", 6.0, 0.0, 100.0), bkgpdf_norm("bkgpdf_norm", "bkgpdf_norm", 40.0, 0.0, 100.0),
      sigclip_norm("sigclip_norm", "sigclip_norm", 0.0001, 0.0, 0.0003), alpha("alpha", "alpha", 1.5, 0.0, 5.0), sigvar("sigvar", "sigvar", 3.0, 0.0, 10.0);
  for (RooRealVar *v : std::vector<RooRealVar *>{&sigx_norm, &sigpdf_norm, &sig2pdf_norm, &bkgpdf_norm, &sigclip_norm, &alpha, &sigvar}) w.import(*v);
  RooFormulaVar sigform_norm("sigform_norm", "", "2*@0", RooArgList(alpha));
  w.import(sigform_norm, RooFit::RecycleConflictNodes());
  RooFormulaVar sigfun("sigfun", "", "0.00025+0*@0", RooArgList(x));
  w.import(sigfun, RooFit::RecycleConflictNodes());
  RooCategory cat("cat", "cat");
  cat.defineType("a", 0);
  cat.defineType("b", 1);
  w.import(cat);

  RooWorkspace wsys("wsys", "wsys");
  put(wsys, "bkg", times(bkg, 2));
  put(wsys, "bkg_bigUp", times(bkg, 1.5));
  put(wsys, "bkg_bigDown", times(bkg, 0.5));
  TFile f("ws_pdf.root", "RECREATE");
  w.Write();
  wsys.Write();
  f.Close();

  RooWorkspace u("w", "w");
  put(u, "data_obs", {10, 12, 9, 11});
  put(u, "sig", {1, 2, 3, 0.5});
  put(u, "bkg", bkg);
  RooRealVar lo("lo", "lo", 0.0), hi("hi", "hi", 4.0), y("y", "y", 1.0, 0.0, 4.0);
  y.setBinning(RooParamBinning(lo, hi, 4));
  u.import(y);
  u.import(alpha);
  u.writeToFile("ws_unread.root");
}
