# usage: python ext2_diag_frztable.py DIR CHANNEL TAG...   (DIR holds n_TAG/, t_TAG/ diagnostics outputs and f_TAG/ front-end outputs)
import json, uproot, numpy as np, os, sys
d0, ch, tags = sys.argv[1], sys.argv[2], sys.argv[3:]
os.chdir(d0)
print(f"channel {ch}, per bin: [prefit total_background, fit_b total, fit_s total] errors")
for tag in tags:
    out = {}
    for d in ['n_', 't_']:
        try:
            j = json.load(open(d + tag + '/diagnostics.json'))
            bins = [b for b in j['fit_b']['bins'] if b == ch or b.startswith(ch + '__')]
            out[d] = [[round(j['prefit']['bins'][b]['total_background'][1], 4) for b in bins],
                      [round(j['fit_b']['bins'][b]['total'][1], 4) for b in bins],
                      [round(j['fit_s']['bins'][b]['total'][1], 4) for b in bins]]
        except Exception as e:
            out[d] = f'ERR {e}'
    try:
        f = uproot.open('f_' + tag + '/fitDiagnosticsTest.root')
        row = []
        for s, p in [('shapes_prefit', 'total_background'), ('shapes_fit_b', 'total'), ('shapes_fit_s', 'total')]:
            try:
                row.append([round(float(x), 4) for x in np.sqrt(f[f'{s}/{ch}/{p}'].variances())])
            except Exception:
                row.append('missing')
        out['f_'] = row
    except Exception as e:
        out['f_'] = f'ERR {e}'
    print(f"{tag:8s} native-linear {out['n_']}\n{'':8s} native-toys   {out['t_']}\n{'':8s} front-end     {out['f_']}")
