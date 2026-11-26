// Write hists.root, the synthetic histograms of the cards in tests/vectors/validate (run once; the file is
// committed). Every histogram is a TH1F over [0, nbins). Contents and errors are chosen to be exact in float, so
// the expected numbers in tests/validate.rs can be worked out by hand. "no Sumw2" means the histogram is filled
// with SetBinContent only (fEntries > 0, no fSumw2 array).
//
//   cd <scratch dir> && micromamba run -n dwg_analysis root -l -b -q <repo>/tests/vectors/validate/make_validate_fixture.C \
//     && mv hists.root <repo>/tests/vectors/validate/
#include <cmath>
#include <limits>
#include <vector>

#include "TDirectory.h"
#include "TFile.h"
#include "TH1D.h"
#include "TH1F.h"

// contents c; errors e (empty: no Sumw2)
void put(TDirectory *d, const char *name, std::vector<double> c, std::vector<double> e = {}) {
  d->cd();
  TH1F h(name, name, c.size(), 0, c.size());
  if (!e.empty()) h.Sumw2();
  for (size_t i = 0; i < c.size(); ++i) {
    h.SetBinContent(i + 1, c[i]);
    if (!e.empty()) h.SetBinError(i + 1, e[i]);
  }
  h.Write();
}

void make_validate_fixture() {
  TH1::AddDirectory(false);
  TFile f("hists.root", "RECREATE");

  // official.txt, channel sr (3 bins)
  TDirectory *sr = f.mkdir("sr");
  put(sr, "data_obs", {10, 6, 0});
  put(sr, "sig", {2, 1, 1}, {0.125, 0.125, 0.125});
  put(sr, "sig_emptyupUp", {0, 0, 0}, {0, 0, 0});
  put(sr, "sig_emptyupDown", {2, 1, 1}, {0.125, 0.125, 0.125});
  put(sr, "sigtiny", {0.001, 0.001, 0.001}, {0.0001, 0.0001, 0.0001});
  put(sr, "bkg", {6, 4, 0}, {0.5, 0.25, 0});
  put(sr, "bkg_jesUp", {7.5, 5, 0}, {0.5, 0.25, 0});    // x1.25, the same shape
  put(sr, "bkg_jesDown", {4.5, 3, 0}, {0.5, 0.25, 0});  // x0.75, the same shape
  put(sr, "bkg_resUp", {6, 5, 0}, {0.5, 0.25, 0});      // x1.1
  put(sr, "bkg_resDown", {7, 5, 0}, {0.5, 0.25, 0});    // x1.2
  put(sr, "bkg_sameUp", {7, 4, 0}, {0.5, 0.25, 0});     // x1.1
  put(sr, "bkg_sameDown", {7, 4, 0}, {0.5, 0.25, 0});   // identical to Up
  put(sr, "qcd", {1, 1, 0});                            // no Sumw2: errors sqrt(N)
  put(sr, "empty", {0, 0, 0});                          // no Sumw2, integral 0
  put(sr, "empty_jesUp", {0, 0, 0});
  put(sr, "empty_jesDown", {0, 0, 0});

  // official.txt, channel cr (2 bins): a background bin with relative error 2.5
  TDirectory *cr = f.mkdir("cr");
  put(cr, "data_obs", {5, 1});
  put(cr, "sig", {0.5, 0.5}, {0.0625, 0.0625});
  put(cr, "bkg", {4, 0.125}, {0.25, 0.3125});

  // official.txt, channel one (1 bin)
  TDirectory *one = f.mkdir("one");
  put(one, "data_obs", {3});
  put(one, "sig", {1}, {0.125});
  put(one, "bkg", {2}, {0.25});
  put(one, "bkg_jesUp", {2.125}, {0.25});
  put(one, "bkg_jesDown", {1.875}, {0.25});

  // clean.txt, channel ok (3 bins): nothing of the eleven fires
  TDirectory *ok = f.mkdir("ok");
  put(ok, "data_obs", {12, 8, 4});
  put(ok, "sig", {1, 1, 1}, {0.25, 0.25, 0.25});
  put(ok, "bkg", {10, 6, 3}, {0.5, 0.375, 0.25});
  put(ok, "bkg_jesUp", {10.5, 6, 3}, {0.5, 0.375, 0.25});
  put(ok, "bkg_jesDown", {9.5, 6, 3}, {0.5, 0.375, 0.25});
  put(ok, "bkg_onlyupUp", {10.5, 6, 3}, {0.5, 0.375, 0.25});      // a shape? with Up and no Down
  put(ok, "bkg_onlydownDown", {9.5, 6, 3}, {0.5, 0.375, 0.25});  // a shape? with Down and no Up
  {
    // a TH1D variation of the TH1F nominal: Combine's "Mismatched shape types"
    ok->cd();
    TH1D up("bkg_classUp", "bkg_classUp", 3, 0, 3), down("bkg_classDown", "bkg_classDown", 3, 0, 3);
    up.Sumw2();
    down.Sumw2();
    double u[] = {10.5, 6, 3}, d[] = {9.5, 6, 3}, e[] = {0.5, 0.375, 0.25};
    for (int i = 0; i < 3; ++i) {
      up.SetBinContent(i + 1, u[i]);
      up.SetBinError(i + 1, e[i]);
      down.SetBinContent(i + 1, d[i]);
      down.SetBinError(i + 1, e[i]);
    }
    up.Write();
    down.Write();
  }

  // broken.txt, channel odd (3 bins): what Combine stops on, and negative / non-finite bins
  TDirectory *odd = f.mkdir("odd");
  put(odd, "data_obs", {4, 2.5, 1});
  put(odd, "sig", {1, 1, 1}, {0.25, 0.25, 0.25});
  put(odd, "bkg", {3, -0.5, 1}, {0.5, 0.25, 0.25});
  put(odd, "bkg_jesUp", {3, 0.5, 1}, {0.5, 0.25, 0.25});
  put(odd, "bkg_jesDown", {-3, -0.5, -1}, {0.5, 0.25, 0.25});  // integral -4.5
  put(odd, "nan", {1, std::numeric_limits<double>::quiet_NaN(), 1}, {0.25, 0.25, 0.25});
  put(odd, "zero", {0, 0, 0}, {0, 0, 0});
  put(odd, "short", {1, 1}, {0.25, 0.25});

  // channel nanerr (3 bins): finite contents with a NaN error, in data_obs (as in the input file of Combine's own
  // shapes tutorial, where nothing reads it) and in a template (read only by autoMCStats)
  const double nan = std::numeric_limits<double>::quiet_NaN();
  TDirectory *nanerr = f.mkdir("nanerr");
  put(nanerr, "data_obs", {10, 6, 3}, {nan, 2.5, 1.75});
  put(nanerr, "sig", {1, 1, 1}, {0.25, 0.25, 0.25});
  put(nanerr, "bkg", {9, 5, 2}, {0.5, nan, 0.25});
  f.Close();
}
