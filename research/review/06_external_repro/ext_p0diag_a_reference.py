# Independent reference for the 1-bin card bb.txt: explicit Barlow-Beeston-lite parameter x in the covariance.
# mu = r*1 + 100*exp(0.1*theta) + 10*x ; NLL = mu - n ln mu + theta^2/2 + x^2/2 ; n = 100 ; MLE at 0.
import numpy as np
n = 100.0
def hess(J):  # Gauss-Newton is exact at the MLE here since mu = n (residual term vanishes)
    J = np.array(J, float); H = np.outer(J, J) * n / n**2
    return H
rng = np.random.default_rng(1)
for label, J, prior in [("fit_b (theta,x)", [10, 10], [1, 1]), ("fit_s (r,theta,x)", [1, 10, 10], [0, 1, 1])]:
    H = hess(J) + np.diag(prior)
    C = np.linalg.inv(H)
    lin = np.sqrt(np.array(J) @ C @ np.array(J))
    # marginal covariance of the non-BB params (what the tool reports) and the tool's formula
    Cm = C[:-1, :-1]; Jm = np.array(J[:-1])
    sx = 1/np.sqrt(1 + n*10**2/n**2)   # s_x from src/diagnostics.rs:646
    tool = np.sqrt(Jm @ Cm @ Jm + (10*sx)**2)
    # nonlinear MC from full covariance incl. x
    z = rng.multivariate_normal(np.zeros(len(J)), C, size=400000)
    if len(J) == 2: mu = 100*np.exp(0.1*z[:,0]) + 10*z[:,1]
    else: mu = z[:,0] + 100*np.exp(0.1*z[:,1]) + 10*z[:,2]
    rms = np.sqrt(np.mean((mu - 100)**2))
    print(f"{label}: exact-linear sigma = {lin:.4f}; tool formula = {tool:.4f} ({100*(tool/lin-1):+.1f}%); "
          f"MC (full cov, nonlinear lnN) rms = {rms:.4f}; marginal sd = {np.sqrt(np.diag(Cm))}")
