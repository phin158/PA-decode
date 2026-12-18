import torch
import numpy as np
import _path  # noqa: F401
from pa_decode.kkt_audit import directional_gradient_check, kkt_residuals

class ToyASOT:
    def __init__(self, Cv): self.Cv=Cv
    def mult_Cv(self, filt, X): return torch.einsum('ij,bjk->bik', self.Cv, X)
    def grad_fgw(self, T, cost, alpha, filt):
        return alpha*self.mult_Cv(filt, T.sum(2,keepdim=True)-T)+(1-alpha)*cost
    def grad_entropy(self,T,eps): return -torch.log(T+1e-12)*eps

def test_directional_fd_and_autograd_match_solver_gradient():
    torch.manual_seed(0)
    N,K=8,4
    A=torch.rand(N,N,dtype=torch.float64); Cv=(A+A.T)/2
    T=torch.rand(1,N,K,dtype=torch.float64); T=T/T.sum(2,keepdim=True)/N
    cost=torch.rand(1,N,K,dtype=torch.float64)
    asot=ToyASOT(Cv)
    out=directional_gradient_check(T,cost,Cv,.04,.6,asot,h=1e-5)
    assert out['direction_row_sum_max'] < 1e-12
    assert out['fd_rel_error'] < 1e-5
    assert out['autograd_vs_solver_abs_error'] < 1e-10

def test_kkt_residuals_zero_for_constructed_stationary_gradient():
    rng=np.random.default_rng(0); N,K=6,4
    nu=rng.dirichlet(np.ones(K)); beta=rng.normal(size=K); beta-=beta.mean()
    m=np.exp(np.log(nu)+beta/.7); m/=m.sum()
    a=rng.normal(size=N)
    # grad G = -a_i - beta_j; then adding KL gradient is row-constant up to gauge.
    grad= -a[:,None]-beta[None,:]
    out=kkt_residuals(grad,m,nu,.7)
    assert out['inner_kkt_rmse'] < 1e-12
    assert out['outer_kkt_inf'] < 2e-12
