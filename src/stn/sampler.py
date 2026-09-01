import torch
import torch.nn as nn
import torch.nn.functional as F

def i0(x):
    """
    Modified Bessel function of the first kind, order 0: I_0(x)
    Uses series expansion for small x and asymptotic approximation for large x.
    Clamps large values to prevent overflow.
    """
    x = torch.abs(x)
    
    # Clamp to prevent overflow (exp(x) overflows around x > 700)
    x = torch.clamp(x, max=100)
    
    small_mask = x < 8.0
    large_mask = ~small_mask
    
    result = torch.zeros_like(x)
    
    if torch.any(small_mask):
        x_small = x[small_mask]
        t = x_small / 2.0
        t_sq = t * t
        
        # Series: I_0(x) = 1 + (x²/4)/1!² + (x²/4)²/2!² + ...
        series = (1.0 + 
                 t_sq / (1.0 * 1.0) +
                 t_sq**2 / (1.0 * 1.0 * 2.0 * 2.0) +
                 t_sq**3 / (1.0 * 1.0 * 2.0 * 2.0 * 3.0 * 3.0) +
                 t_sq**4 / (1.0 * 1.0 * 2.0 * 2.0 * 3.0 * 3.0 * 4.0 * 4.0) +
                 t_sq**5 / (1.0 * 1.0 * 2.0 * 2.0 * 3.0 * 3.0 * 4.0 * 4.0 * 5.0 * 5.0))
        
        result[small_mask] = series
    
    if torch.any(large_mask):
        x_large = x[large_mask]
        exp_x = torch.exp(x_large)
        sqrt_2pi_x = torch.sqrt(2 * torch.pi * x_large)
        
        inv_x = 1.0 / x_large
        asymptotic = (1.0 - 
                     1.0 * inv_x / 8.0 + 
                     9.0 * inv_x**2 / 128.0 -
                     75.0 * inv_x**3 / 1024.0)
        
        result[large_mask] = (exp_x / sqrt_2pi_x) * asymptotic
    
    return result


def i1(x):
    """
    Modified Bessel function of the first kind, order 1: I_1(x)
    Uses series expansion for small x and asymptotic approximation for large x.
    Clamps large values to prevent overflow.
    """
    x = torch.abs(x)
    
    # Clamp to prevent overflow (exp(x) overflows around x > 700)
    x = torch.clamp(x, max=100)
    
    small_mask = x < 8.0
    large_mask = ~small_mask
    
    result = torch.zeros_like(x)
    
    # Small x case: series expansion
    # I_1(x) = (x/2) * [1 + (x²/4)/1!2! + (x²/4)²/2!3! + ...]
    if torch.any(small_mask):
        x_small = x[small_mask]
        t = x_small / 2.0
        t_sq = t * t
        
        series = (1.0 + 
                 t_sq / (1.0 * 2.0) +
                 t_sq**2 / (1.0 * 2.0 * 2.0 * 3.0) +
                 t_sq**3 / (1.0 * 2.0 * 2.0 * 3.0 * 3.0 * 4.0) +
                 t_sq**4 / (1.0 * 2.0 * 2.0 * 3.0 * 3.0 * 4.0 * 4.0 * 5.0) +
                 t_sq**5 / (1.0 * 2.0 * 2.0 * 3.0 * 3.0 * 4.0 * 4.0 * 5.0 * 5.0 * 6.0))
        
        result[small_mask] = t * series
    
    # Large x case: asymptotic approximation
    # I_1(x) ≈ exp(x)/√(2πx) * [1 + 3/(8x) + 15/(128x²) + ...]
    if torch.any(large_mask):
        x_large = x[large_mask]
        exp_x = torch.exp(x_large)
        sqrt_2pi_x = torch.sqrt(2 * torch.pi * x_large)
        
        inv_x = 1.0 / x_large
        asymptotic = (1.0 + 
                     3.0 * inv_x / 8.0 + 
                     15.0 * inv_x**2 / 128.0 +
                     105.0 * inv_x**3 / 1024.0)
        
        result[large_mask] = (exp_x / sqrt_2pi_x) * asymptotic
    
    return result


class VonMisesSampler(nn.Module):
    """Sample from von Mises distribution using PyTorch's built-in distribution."""
    
    def __init__(self, temperature):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, mean: torch.Tensor, kappa_raw: torch.Tensor, placeholder: torch.Tensor,
            num_samples: int = 1):
        """
        Sample from von Mises distribution.
        
        Args:
            mean: [B, D] mean angles (in radians)
            kappa_raw: [B, 1] or [B, D] raw concentration parameter (passed through softplus)
            placeholder: unused, for interface compatibility
            num_samples: number of samples to draw
            
        Returns:
            [B, num_samples, D] samples from von Mises
        """
        B, D = mean.shape
        
        # Ensure kappa_raw is scalar per batch
        if kappa_raw.shape[-1] > 1:
            kappa_raw = kappa_raw.mean(dim=-1, keepdim=True)  # [B, 1]
        
        # Compute concentration parameter
        kappa = F.softplus(kappa_raw) + 1e-6  # [B, 1], ensure positive
        kappa = kappa * self.temperature
        
        # Flatten for distribution sampling
        mean_flat = mean.reshape(-1)  # [B*D]
        kappa_flat = kappa.expand(B, D).reshape(-1)  # [B*D]
        
        # Create von Mises distribution using PyTorch's built-in
        von_mises = torch.distributions.VonMises(mean_flat, kappa_flat)
        
        # Sample from von Mises
        if num_samples > 0:
            # Sample [num_samples, B*D] and reshape to [B, num_samples, D]
            samples = von_mises.rsample((num_samples,))  # [num_samples, B*D]
            samples = samples.permute(1, 0)  # [B*D, num_samples]
            samples = samples.reshape(B, D, num_samples)  # [B, D, num_samples]
            samples = samples.permute(0, 2, 1)  # [B, num_samples, D]
            
            return mean.unsqueeze(1) + samples
        
        return mean.unsqueeze(1)
    

class GaussSampler(nn.Module):
    def __init__(self, temperature):
        super().__init__()
        self.temperature = temperature

    # NOTE placeholder just to maintain the same interface (num params) for Gauss and Gamma
    def forward(self, mean: torch.Tensor, log_var_raw: torch.Tensor, 
                placeholder: torch.Tensor, num_samples: int = 1):
        B, D = mean.shape
        log_var = torch.tanh(log_var_raw) * 6 - 4
        std = torch.exp(0.5 * log_var)
        
        if num_samples > 0:
            eps = torch.randn(B, num_samples, D, device=mean.device, dtype=mean.dtype)
            return mean.unsqueeze(1) + std.unsqueeze(1) * eps * self.temperature
        
        return mean.unsqueeze(1)


class StudentTSampler(nn.Module):
    def __init__(self, temperature):
        super().__init__()

        self.temperature = temperature
    
    def forward(self, mean: torch.Tensor, alpha_raw: torch.Tensor, beta_raw: torch.Tensor,
            num_samples: int = 1):
        """
        Sample from a Student-t marginal induced by a Gamma hyperprior on precision.
        mean: [B, D]
        alpha_raw, beta_raw: raw network outputs -> converted to positive via softplus
        returns: [B, num_samples, D]
        """
        B, D = mean.shape
        alpha = F.softplus(alpha_raw) + 1e-6
        alpha = torch.nan_to_num(alpha, nan=1e-6)
        beta = F.softplus(beta_raw) + 1e-6
        beta  = torch.nan_to_num(beta,  nan=1e-6)

        # Gamma(shape=alpha, rate=beta) -> precision lambda
        # torch.distributions.Gamma takes concentration (alpha) and rate (beta)
        gamma = torch.distributions.Gamma(alpha, beta)
        # rsample supports reparam for Gamma in PyTorch; request (num_samples,)
        # gamma.rsample((num_samples,)) -> (num_samples, B, D)
        lam = gamma.rsample((num_samples,))  # [num_samples, B, D]
        lam = lam.permute(1, 0, 2)  # -> [B, num_samples, D]

        # sample standard normal noise
        eps = torch.randn(B, num_samples, D, device=mean.device, dtype=mean.dtype)
        std = 1.0 / torch.sqrt(lam + 1e-8)
        sample = mean.unsqueeze(1) + eps * std * (self.temperature ** 0.5)
        return sample

class VonMisesKL(nn.Module):
    def __init__(self, prior_kappa=20.0):
        super().__init__()
        self.register_buffer('prior_kappa', torch.tensor(prior_kappa))
        self.batch_count = 0
    
    def forward(self, mu_q: torch.Tensor, kappa_raw_q: torch.Tensor, mu_p: float = 0.0) -> torch.Tensor:
        from src.stn.stn import i0, i1
        
        self.batch_count += 1
        
        kappa_q = F.softplus(kappa_raw_q) + 1e-6
        kappa_p = self.prior_kappa
        
        # Compute Bessel functions
        i0_kappa_p = i0(kappa_p)
        i0_kappa_q = i0(kappa_q)
        i1_kappa_q = i1(kappa_q)
        
        # Clamp to prevent log(0) and division issues
        i0_kappa_p = torch.clamp(i0_kappa_p, min=1e-7)
        i0_kappa_q = torch.clamp(i0_kappa_q, min=1e-7)
        i1_kappa_q = torch.clamp(i1_kappa_q, min=1e-10)
        
        # Compute I_1(kappa_q) / I_0(kappa_q) ratio
        ratio = i1_kappa_q / i0_kappa_q
        
        # KL divergence for von Mises:
        # KL(q||p) = log(I_0(κ_p)) - log(I_0(κ_q)) + κ_q * (I_1(κ_q)/I_0(κ_q)) * (cos(μ_q - μ_p) - 1)
        cos_diff = torch.cos(mu_q - mu_p)
        kl = (torch.log(i0_kappa_p) - 
              torch.log(i0_kappa_q) + 
              kappa_q * ratio * (cos_diff - 1.0))
        
        # Debug only if there's an issue
        if torch.isnan(kl).any():
            print(f"[VonMisesKL] ⚠️  NaN detected in block {self.batch_count}:")
            print(f"  mu_q: min={mu_q.min().item():.6f}, max={mu_q.max().item():.6f}")
            print(f"  kappa_q: min={kappa_q.min().item():.6f}, max={kappa_q.max().item():.6f}")
        
        return kl


class GaussKL(nn.Module):
	def __init__(self, prior_std=0.05, penalize_mean=False):
		super().__init__()
		self.penalize_mean = penalize_mean # Set this to False for STN
		self.register_buffer('prior_log_var', 2 * torch.log(torch.tensor(prior_std)))

	def _get_log_var(self, raw):
		# Bound log_var to prevent numerical explosion
		return torch.tanh(raw) * 5 - 5

	def forward(self, distr_param) -> torch.Tensor:
		def angle_diff(x, y):
			return torch.atan2(torch.sin(x - y), torch.cos(x - y))
		
		def gaussian_kl(mu_q, raw_log_var_q, mu_p, log_var_p):
			log_var_q = self._get_log_var(raw_log_var_q)
			
			# 1. Variance term (Keep this)
			# This forces the predicted variance to match prior variance
			var_term = log_var_p - log_var_q + (torch.exp(log_var_q) / torch.exp(log_var_p)) - 1.0
			
			# 2. Mean term (Conditional)
			# This penalizes predicting non-zero rotation/translation
			if self.penalize_mean:
				mean_term = (mu_q.detach() - mu_p)**2 / torch.exp(log_var_p)
			else:
				mean_term = 0.0
				
			return 0.5 * (var_term + mean_term)

		def wrapped_gaussian_kl(mu_q, raw_log_var_q, mu_p=0.0):
			log_var_q = self._get_log_var(raw_log_var_q)
			
			var_term = self.prior_log_var - log_var_q + (torch.exp(log_var_q) / torch.exp(self.prior_log_var)) - 1.0
			
			if self.penalize_mean:
				diff = angle_diff(mu_q.detach(), mu_p)
				mean_term = diff**2 / torch.exp(self.prior_log_var)
			else:
				mean_term = 0.0
				
			return 0.5 * (var_term + mean_term)

		total_kl = torch.tensor(0.0, device=self.prior_log_var.device)
		
		# Rotation specific handling
		ro_mean, ro_alpha = distr_param.get('ro_mean'), distr_param.get('ro_alpha')
		if ro_mean is not None and ro_alpha is not None:
			if ro_mean.shape[-1] == 2: 
				ro_mean = torch.atan2(ro_mean[..., 1], ro_mean[..., 0])
				ro_alpha = ro_alpha.mean(dim=-1, keepdim=True) if ro_alpha.shape[-1] == 2 else ro_alpha
			total_kl = total_kl + wrapped_gaussian_kl(ro_mean, ro_alpha).mean()

		# Linear parameters
		for key in ['sh', 'sc', 'tr', 're']:
			mu, alpha = distr_param.get(f'{key}_mean'), distr_param.get(f'{key}_alpha')
			if mu is not None and alpha is not None:
				# Assuming prior mean is 0.0 for translations/shear
				# For Scaling (sc), if your prior is 1.0, handle that logic upstream or passed here
				total_kl = total_kl + gaussian_kl(mu, alpha, 0.0, self.prior_log_var).mean()
		
		return total_kl
	

class GammaKL(nn.Module):
	def forward(self, alpha_q: torch.Tensor, beta_q: torch.Tensor,
				  alpha_p: float = 2.0, beta_p: float = 1.0) -> torch.Tensor:
		"""KL( Gamma(alpha_q, beta_q) || Gamma(alpha_p, beta_p) )
		Uses shape-rate parameterization. Returns kl per element.
		"""
		# ensure positivity
		alpha_q = F.softplus(alpha_q) + 1e-8
		beta_q = F.softplus(beta_q) + 1e-8
		a_q = alpha_q
		b_q = beta_q
		a_p = torch.tensor(alpha_p, device=alpha_q.device, dtype=alpha_q.dtype)
		b_p = torch.tensor(beta_p, device=alpha_q.device, dtype=alpha_q.dtype)

		# Digamma and lgamma
		term1 = (a_q - a_p) * (torch.digamma(a_q))
		term2 = torch.lgamma(a_p) - torch.lgamma(a_q)
		term3 = a_p * (torch.log(b_q) - torch.log(b_p))
		term4 = a_q * (b_p / b_q - 1.0)
		kl = term1 + term2 + term3 + term4
		return kl


class UnitVectorSampler(nn.Module):
    def __init__(self, temperature=1.0, eps=1e-8):
        super().__init__()
        self.temperature = temperature
        self.eps = eps

    def forward(self, mean, log_var_raw, placeholder, num_samples=1):
        B, D = mean.shape

        log_var = torch.tanh(log_var_raw) * 6 - 4
        std = torch.exp(0.5 * log_var) * self.temperature

        if num_samples > 0:
            eps = torch.randn(B, num_samples, D, device=mean.device, dtype=mean.dtype)
            z = mean.unsqueeze(1) + std.unsqueeze(1) * eps
            return F.normalize(z, dim=-1, eps=self.eps)

        return F.normalize(mean.unsqueeze(1), dim=-1, eps=self.eps)
    

class UnitVectorKL(nn.Module):
    def __init__(self, prior_std=1.0):
        super().__init__()
        self.register_buffer("prior_log_var", torch.log(torch.tensor(prior_std**2)))

    def _get_log_var(self, raw):
        return torch.tanh(raw) * 6 - 4

    def forward(self, mean, raw_log_var):
        log_var_q = self._get_log_var(raw_log_var)
        var_q = torch.exp(log_var_q)
        var_p = torch.exp(self.prior_log_var)

        # Penalize deviation from identity rotation [1, 0]
        identity = torch.tensor([1., 0.], device=mean.device, dtype=mean.dtype)
        mean_deviation = ((mean - identity) ** 2).sum(dim=-1, keepdim=True)

        kl = (
            self.prior_log_var
            - log_var_q
            + (var_q + mean_deviation) / var_p  # ← Fixed!
            - 1.0
        )
        return 0.5 * kl.sum(dim=-1)


def compute_kl_loss(distribution_params, prior: str, unit_rot=False, device='cpu'):
    total_kl = torch.zeros((), device=device)
    if distribution_params is None:
        return total_kl

    sampler_prior = prior.lower()
    for key in ["sh", "sc", "tr", "re", "ro"]:
        mean = distribution_params.get(f"{key}_mean")
        alpha = distribution_params.get(f"{key}_alpha")
        beta = distribution_params.get(f"{key}_beta")
        if mean is None or alpha is None:
            continue

        # if key == "ro" and unit_rot:
        #     kl_fn = UnitVectorKL()
        #     log_var = alpha
        #     total_kl = total_kl + kl_fn(mean, log_var).mean()
        #     continue

        if sampler_prior == "gauss":
            kl_fn = GaussKL()
            total_kl = total_kl + kl_fn({f"{key}_mean": mean, f"{key}_alpha": alpha}).mean()
        elif sampler_prior == "vonmises":
            kl_fn = VonMisesKL()
            if mean.shape[-1] == 2:
                mean = torch.atan2(mean[..., 1], mean[..., 0])
            total_kl = total_kl + kl_fn(mean, alpha).mean()
        elif sampler_prior == "gamma":
            kl_fn = GammaKL()
            total_kl = total_kl + kl_fn(alpha, beta).sum(dim=-1).mean()
        else:
            raise NotImplementedError(f"Unknown prior: {prior}")

    return total_kl
