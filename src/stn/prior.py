import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple
import math


def sample_von_mises(mean_2d: torch.Tensor, log_kappa: torch.Tensor,
                     num_samples: int = 1) -> torch.Tensor:
    m_unit = F.normalize(mean_2d, dim=-1, eps=1e-6)
    mu = torch.atan2(m_unit[..., 1], m_unit[..., 0])
    log_kappa = log_kappa.squeeze(-1).clamp(min=-13.8, max=math.log(100.0))  # ≈ [1e-6, 100]
    kappa = log_kappa.exp()
    vm = torch.distributions.VonMises(torch.zeros_like(mu), kappa)
    eps = vm.sample((num_samples,)).permute(1, 0)
    samples = mu.unsqueeze(1) + eps
    return torch.stack([samples.cos(), samples.sin()], dim=-1)


def von_mises_kl(mean_2d: torch.Tensor, log_kappa: torch.Tensor,
                 prior_kappa: float = 0.0, prior_mu: float = 0.0) -> torch.Tensor:
    """KL( VonMises(mu_q, kappa_q) || VonMises(prior_mu, prior_kappa) ).

    prior_kappa=0  -> uniform prior on S^1; KL depends only on q's concentration,
                      not on its mean direction. Correct choice under uniform
                      rotation augmentation, where the target inverse rotation
                      is uniform over the circle.
    prior_kappa>0  -> direction-biased prior centred at prior_mu. Sensible for
                      upright-canonical data where the identity rotation is the
                      expected correction.
    """
    log_kappa = log_kappa.squeeze(-1).clamp(min=-13.8, max=math.log(100.0))
    kappa = log_kappa.exp()
    log_i0_q = kappa + torch.log(torch.special.i0e(kappa).clamp_min(1e-30))
    ratio = torch.special.i1e(kappa) / torch.special.i0e(kappa).clamp_min(1e-30)

    if prior_kappa == 0.0:
        # I_0(0) = 1 so log_i0_p = 0, and the kp * cos(mu - prior_mu) term drops.
        # No need to recover mu from mean_2d.
        return -log_i0_q + kappa * ratio

    kp = torch.as_tensor(prior_kappa, device=kappa.device, dtype=kappa.dtype)
    log_i0_p = kp + torch.log(torch.special.i0e(kp).clamp_min(1e-30))
    m_unit = F.normalize(mean_2d, dim=-1, eps=1e-6)
    mu = torch.atan2(m_unit[..., 1], m_unit[..., 0])
    return log_i0_p - log_i0_q + (kappa - kp * torch.cos(mu - prior_mu)) * ratio


# Weakly-informative Gamma prior on the precision tau of the variational Normal.
# alpha=2, beta=1 -> E[tau]=2, Var[tau]=2; mode at tau=1; finite mean and variance.
# Equivalent (via Normal-Gamma marginalization) to a Student-t with nu = 2*alpha = 4
# degrees of freedom, scale sigma^2 = beta/alpha = 0.5. Heavier-tailed than Normal,
# but still has finite variance (nu > 2).
GAMMA_PRIOR_ALPHA = 2.0
GAMMA_PRIOR_BETA = 1.0
 
 
def split_mean_alpha_beta(t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Layout: [mean, alpha_raw, beta_raw] along the last axis; last dim must be 3 * N.
    if t.shape[-1] % 3 != 0:
        raise ValueError(f"Last dim must be divisible by 3, got {t.shape[-1]}")
    mean, alpha_raw, beta_raw = t.chunk(3, dim=-1)
    return mean, alpha_raw, beta_raw
 
 
def sample_student_t(
	mean: torch.Tensor,
	alpha_raw: torch.Tensor,
	beta_raw: torch.Tensor,
	num_samples: int = 1,
	temperature: float = 1.0,
) -> torch.Tensor:
	"""Sample a Student-t via the Normal-Gamma scale mixture.
 
	Construction: draw precision  tau ~ Gamma(alpha, beta),  then  x ~ N(mean, tau^-1).
	Marginalising tau yields  x ~ Student-t(2*alpha, mean, beta/alpha).
	This is the Stan/PRML reparameterization recipe for heavy-tailed posteriors —
	useful here because it lets the network learn its own degrees of freedom (via
	alpha) and scale (via beta) per component, rather than fixing them.
 
	Shapes: mean, alpha_raw, beta_raw : [B, D].  returns: [B, num_samples, D].
	"""
	B, D = mean.shape
	# softplus + eps: enforce Gamma's positive support on alpha, beta.
	alpha = F.softplus(alpha_raw) + 1e-6
	beta = F.softplus(beta_raw) + 1e-6
	# rsample is the implicit reparameterization for Gamma in torch (Figurnov+ 2018),
	# so gradients flow through alpha, beta.
	lam = torch.distributions.Gamma(alpha, beta).rsample((num_samples,))   # [S, B, D]
	lam = lam.permute(1, 0, 2)                                             # [B, S, D]
	eps = torch.randn(B, num_samples, D, device=mean.device, dtype=mean.dtype)
	# std = tau^{-1/2}; temperature rescales the sampling spread without changing
	# the prior's KL (acts only on the realised noise, not on the variational q).
	std = 1.0 / torch.sqrt(lam + 1e-8)
	return mean.unsqueeze(1) + eps * std * (temperature ** 0.5)
 

def init_identity_matrix(linear: nn.Linear, prob: bool) -> None:
    """Initialise the final linear so the predicted affine is the identity at step 0.

    Standard STN trick (Jaderberg et al. 2015): bias = [1,0,0, 0,1,0], weight ~ 0.
    For `prob`, additionally seed the raw alpha/beta outputs so that after softplus
    they sit near the prior — initial KL is small, training starts from a sensible
    Normal-Gamma posterior.
    """
    identity = torch.tensor([1., 0., 0., 0., 1., 0.], dtype=linear.bias.dtype)
    if prob:
        alpha = torch.full((6,), 2.0, dtype=linear.bias.dtype)
        beta = torch.full((6,), 1.0, dtype=linear.bias.dtype)
        linear.bias.data = torch.cat([identity, alpha, beta])
    else:
        linear.bias.data = identity
    nn.init.normal_(linear.weight, mean=0., std=0.01)
    linear.weight.data *= 0.01


def init_identity_head(linear: nn.Linear, head: str, prob: bool) -> None:
    if head == 'rotation':
        init = [1., 0.]
        if prob:
            init = init + [math.log(20.0)]  # von Mises log κ
    else:
        if head == 'translation':
            init = [0., 0.]
        elif head in ('scaling', 'shearing'):
            init = [0.]
        elif head == 'reflection':
            init = [1.]
        else:
            raise ValueError(f"unknown head: {head}")
        if prob:
            ab = [-1.0] * len(init)
            init = init + ab + ab

    linear.bias.data = torch.tensor(init, dtype=linear.bias.dtype)
    linear.weight.data.zero_()
    
 
def gamma_kl(
	alpha_q_raw: torch.Tensor,
	beta_q_raw: torch.Tensor,
	alpha_p: float = GAMMA_PRIOR_ALPHA,
	beta_p: float = GAMMA_PRIOR_BETA,
) -> torch.Tensor:
	"""KL( Gamma(a_q, b_q) || Gamma(a_p, b_p) ), shape-rate parameterization.
 
	Closed form (see e.g. Penny 2001, "KL Divergences of Normal, Gamma, Dirichlet
	and Wishart densities"):
 
		KL = (a_q - a_p) * psi(a_q)
			 + lgamma(a_p) - lgamma(a_q)
			 + a_p * (log b_q - log b_p)
			 + a_q * (b_p / b_q - 1)
 
	Acts as a regulariser pulling the per-component posterior Gamma over precision
	toward the prior. Returns per-element KL; reduce with .sum(-1).mean() at the
	call site to align with batch-/component-averaging conventions.
	"""
	a_q = F.softplus(alpha_q_raw) + 1e-8
	b_q = F.softplus(beta_q_raw) + 1e-8
	a_p = torch.as_tensor(alpha_p, device=a_q.device, dtype=a_q.dtype)
	b_p = torch.as_tensor(beta_p, device=a_q.device, dtype=a_q.dtype)
	return (
		(a_q - a_p) * torch.digamma(a_q)
		+ torch.lgamma(a_p) - torch.lgamma(a_q)
		+ a_p * (torch.log(b_q) - torch.log(b_p))
		+ a_q * (b_p / b_q - 1.0)
	)