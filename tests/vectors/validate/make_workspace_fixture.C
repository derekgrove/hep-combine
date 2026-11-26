// Write ws.root, the RooWorkspace of the cards in tests/validate.rs (run once; the file is committed). Written with
// ROOT 6.34.10, the ROOT of the Combine v10.3.1 environment in which CombineHarvester's ValidateDatacards.py was run
// on those cards.
//
// The workspace `w` holds
//   alpha                       a RooRealVar, 1.5 in [0, 5]: what a `rateParam` or `extArg` line takes from a workspace
//   data_obs, sig, sigtiny, bkg RooDataHists over x (4 bins of [0, 4]) with contents 10 12 9 11, 1 2 3 0.5,
//                               0.001 0 0 0 and 9 10 9 10: the processes of a card whose shapes are in a workspace.
//                               CombineHarvester takes their sums of entries as the rates (6.5 and 0.001 for the
//                               signals), whatever the card's rate line says.
//
//   cd <scratch dir> && root -l -b -q <repo>/tests/vectors/validate/make_workspace_fixture.C \
//     && mv ws.root <repo>/tests/vectors/validate/
#include <vector>

#include "RooArgList.h"
#include "RooDataHist.h"
#include "RooRealVar.h"
#include "RooWorkspace.h"
#include "TH1F.h"

void make_workspace_fixture() {
  RooWorkspace w("w", "w");
  RooRealVar x("x", "x", 0, 4);
  x.setBins(4);
  auto put = [&](const char *name, std::vector<double> c) {
    TH1F h((std::string("h_") + name).c_str(), "", 4, 0, 4);
    for (size_t i = 0; i < c.size(); ++i) h.SetBinContent(i + 1, c[i]);
    RooDataHist d(name, name, RooArgList(x), &h);
    w.import(d);
  };
  put("data_obs", {10, 12, 9, 11});
  put("sig", {1, 2, 3, 0.5});
  put("sigtiny", {0.001, 0, 0, 0});
  put("bkg", {9, 10, 9, 10});
  RooRealVar alpha("alpha", "alpha", 1.5, 0, 5);
  w.import(alpha);
  w.writeToFile("ws.root");
}
