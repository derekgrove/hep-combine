import ROOT, array, sys
f = ROOT.TFile("ref.root", "RECREATE", "", 0)
t = ROOT.TTree("limit", "limit")
L, E, M = array.array('d',[0]), array.array('d',[0]), array.array('d',[0])
S, T, I, C = array.array('i',[0]), array.array('i',[0]), array.array('i',[0]), array.array('i',[0])
a, b, q = array.array('f',[0]), array.array('f',[0]), array.array('f',[0])
t.Branch("limit", L, "limit/D"); t.Branch("limitErr", E, "limitErr/D"); t.Branch("mh", M, "mh/D")
t.Branch("syst", S, "syst/I"); t.Branch("iToy", T, "iToy/I"); t.Branch("iSeed", I, "iSeed/I"); t.Branch("iChannel", C, "iChannel/I")
t.Branch("t_cpu", a, "t_cpu/F"); t.Branch("t_real", b, "t_real/F"); t.Branch("quantileExpected", q, "quantileExpected/F")
for i,(l,qq) in enumerate([(1.5,0.025),(2.5,0.16),(3.5,-1)]):
    L[0]=l;E[0]=0;M[0]=120;S[0]=1;T[0]=0;I[0]=123456;C[0]=0;a[0]=0;b[0]=0;q[0]=qq;t.Fill()
t.Write(); f.Close()
