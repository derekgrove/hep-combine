// Write shapes.root, the histograms of tests/vectors/mcstats.txt (run once; the file is committed):
// one-bin TH1F `<bin>/<process>` with the card's rates as contents and these MC errors:
//   A/sig 2.0 ± 0.5, A/bkg 10.0 ± 1.5, B/sig 1.0 ± 0.3, B/bkg 0.5 ± 0.6 (error above yield).
//
//   cd <scratch dir> && root -l -b -q <repo>/tests/vectors/make_shapes_fixture.C && mv shapes.root <repo>/tests/vectors/
#include "TDirectory.h"
#include "TFile.h"
#include "TH1F.h"

void one(TDirectory *d, const char *name, double content, double error) {
  d->cd();
  TH1F h(name, name, 1, 0, 1);
  h.Sumw2();
  h.SetBinContent(1, content);
  h.SetBinError(1, error);
  h.Write();
}

void make_shapes_fixture() {
  TH1::AddDirectory(false);
  TFile f("shapes.root", "RECREATE");
  TDirectory *a = f.mkdir("A");
  one(a, "sig", 2.0, 0.5);
  one(a, "bkg", 10.0, 1.5);
  TDirectory *b = f.mkdir("B");
  one(b, "sig", 1.0, 0.3);
  one(b, "bkg", 0.5, 0.6);
  f.Close();
}
