import pickle
import numpy as np
import os
import math
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision.utils import make_grid
import matplotlib.colors as mcolors
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline
from matplotlib.collections import LineCollection
from scipy.special import i0
from scipy.stats import t as student_t
from src.utils import _np


def _von_mises_panel(ax, rotation, num_grid):
    m = _np(rotation.mean)
    logk = _np(rotation.a).reshape(m.shape[0], -1)[:, 0]
    mu = np.arctan2(m[:, 1], m[:, 0])
    kappa = np.exp(logk)

    theta = np.linspace(-np.pi, np.pi, num_grid, endpoint=False)
    densities = np.exp(kappa[:, None] * np.cos(theta[None, :] - mu[:, None])) \
                / (2 * np.pi * i0(kappa)[:, None])
    density = densities.mean(axis=0)
    density_std = densities.std(axis=0)
    lower = np.clip(density - density_std, 0, None)
    upper = density + density_std

    idx_max = int(np.argmax(density))
    mu_peak = float(theta[idx_max])
    kappa_mean = float(kappa.mean())

    theta_c = np.append(theta, theta[0])
    density_c = np.append(density, density[0])
    lower_c = np.append(lower, lower[0])
    upper_c = np.append(upper, upper[0])
    pts = np.array([theta_c, density_c]).T.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    seg_vals = 0.5 * (density_c[:-1] + density_c[1:])

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_ylim(0, upper.max() * 1.05)
    ax.set_yticks([])
    ax.set_xticks(np.linspace(0, 2 * np.pi, 4, endpoint=False))
    ax.set_xticklabels(
        [r"$0^\circ$", r"$90^\circ$", r"$180^\circ$", r"$270^\circ$"], color="gray"
    )
    ax.tick_params(colors="gray", axis="x", pad=-60)
    ax.grid(alpha=0.2, linewidth=0.5)
    ax.spines["polar"].set_visible(False)

    cmap = mcolors.LinearSegmentedColormap.from_list("vm_blue", ["white", "blue"])
    norm = mcolors.Normalize(vmin=density.min(), vmax=density.max())

    ax.fill_between(theta_c, lower_c, upper_c, color="blue", alpha=0.5,
                    linewidth=0, zorder=1)

    lc = LineCollection(segs, cmap=cmap, norm=norm, linewidth=3.5, zorder=2)
    lc.set_array(seg_vals)
    ax.add_collection(lc)

    ax.plot([mu_peak, mu_peak], [0, density.max()], linestyle="--", color="black",
            linewidth=1, zorder=3)
    ax.annotate(
        rf"${np.degrees(mu_peak):.0f}^\circ$",
        xy=(mu_peak, density.max()),
        xytext=(6, 6),
        textcoords="offset points",
        fontsize=12,
    )
    return lc, rf"$\bar\kappa={kappa_mean:.2f}$"


def _student_t_panel(ax, param, num_grid, name):
    mu = _np(param.mean)
    alpha = np.log1p(np.exp(_np(param.a)))
    beta = np.log1p(np.exp(_np(param.b)))
    if mu.ndim == 1:
        mu, alpha, beta = mu[:, None], alpha[:, None], beta[:, None]
    df = 2 * alpha
    scale = np.sqrt(beta / alpha)
    B, dim = mu.shape

    colors = plt.cm.viridis(np.linspace(0.2, 0.8, max(dim, 2)))
    x_min = float((mu - 4 * scale).min())
    x_max = float((mu + 4 * scale).max())
    x = np.linspace(x_min, x_max, num_grid)

    for d in range(dim):
        pdfs = np.stack(
            [student_t.pdf(x, df=df[b, d], loc=mu[b, d], scale=scale[b, d])
             for b in range(B)],
            axis=0,
        )
        y = pdfs.mean(axis=0)
        mu_mean = float(mu[:, d].mean())
        label = rf"$d_{{{d}}}$" if dim > 1 else None
        ax.plot(x, y, color=colors[d], linewidth=2, label=label)
        ax.fill_between(x, y, alpha=0.15, color=colors[d])
        ax.axvline(mu_mean, linestyle="--", color=colors[d],
                   linewidth=0.8, alpha=0.7)

    ax.set_xlabel(name)
    ax.set_ylabel("density")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.2, linewidth=0.5)
    if dim > 1:
        ax.legend(frameon=False, fontsize=9)


def plot_stn_distribution(stn_output, num_grid=400):
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.size": 10,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.linewidth": 0.6,
        "text.usetex": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    names = ["rotation", "shearing", "scaling", "translation", "reflection"]
    available = [n for n in names
                 if getattr(stn_output, n) is not None
                 and getattr(stn_output, n).mean is not None]
    if not available:
        return None

    n = len(available)
    fig = plt.figure(figsize=(4 * n, 4))

    for i, name in enumerate(available):
        p = getattr(stn_output, name)
        if name == "rotation":
            ax = fig.add_subplot(1, n, i + 1, projection="polar")
            lc, tag = _von_mises_panel(ax, p, num_grid)
            cbar = fig.colorbar(lc, ax=ax, shrink=0.7, pad=0.1)
            cbar.set_label("Density", fontsize=10, labelpad=-50)
            cbar.ax.tick_params(colors="black")
            cbar.outline.set_visible(False)
            ax.set_title(tag, fontsize=10, pad=10)
        else:
            ax = fig.add_subplot(1, n, i + 1)
            _student_t_panel(ax, p, num_grid, name)

    fig.tight_layout()
    return fig


def smooth_polar(values, sigma=1.0, n_out=400):
    arr = np.asarray(values, dtype=float)
    smoothed = gaussian_filter1d(arr, sigma=sigma, mode="wrap")
    n = len(smoothed)
    theta = np.linspace(-np.pi, np.pi, n, endpoint=False)
    theta_ext = np.append(theta, theta[0] + 2 * np.pi)
    smoothed_ext = np.append(smoothed, smoothed[0])
    cs = CubicSpline(theta_ext, smoothed_ext, bc_type="periodic")
    theta_new = np.linspace(-np.pi, np.pi, n_out, endpoint=False)
    return theta_new, cs(theta_new)


def smooth_dist_normalized(dist, sigma=1.0, n_out=400, target_area=1.0):
    r_raw = np.sqrt(np.asarray(dist, dtype=float))
    theta, r = smooth_polar(r_raw, sigma=sigma, n_out=n_out)
    dtheta = 2 * np.pi / len(r)
    area = 0.5 * np.sum(r ** 2) * dtheta
    if area > 0:
        r = r * np.sqrt(target_area / area)
    return theta, r


def _style_polar(ax):
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_yticks([])
    ax.set_xticks(np.linspace(0, 2 * np.pi, 4, endpoint=False))
    ax.set_xticklabels(
        [r"$0^\circ$", r"$90^\circ$", r"$180^\circ$", r"$270^\circ$"], color="gray"
    )
    ax.tick_params(colors="gray", axis="x", pad=-60)
    ax.grid(alpha=0.2, linewidth=0.5)
    ax.spines["polar"].set_visible(False)


def _polar_curve(ax, theta_s, radius_s, color_vals, cmap, vmin, vmax):
    theta_c = np.append(theta_s, theta_s[0])
    radius_c = np.append(radius_s, radius_s[0])
    color_c = np.append(color_vals, color_vals[0])

    pts = np.array([theta_c, radius_c]).T.reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    seg_vals = 0.5 * (color_c[:-1] + color_c[1:])

    ax.set_ylim(0, radius_s.max() * 1.05)
    lc = LineCollection(
        segs, cmap=cmap,
        norm=mcolors.Normalize(vmin=vmin, vmax=vmax), linewidth=3.5,
    )
    lc.set_array(seg_vals)
    ax.add_collection(lc)

    idx = int(np.argmax(radius_s))
    theta_m, r_m = theta_s[idx], radius_s[idx]
    ax.plot([theta_m, theta_m], [0, r_m],
            linestyle="--", color="black", linewidth=1, zorder=1)
    ax.annotate(
        rf"${np.degrees(theta_m):.0f}^\circ$",
        xy=(theta_m, r_m), xytext=(6, 6),
        textcoords="offset points", fontsize=11,
    )
    return lc


def avg_orbit_plot(dataset_name: str, ckpt_name: str, transf_name: str,
                   temperature: float = 0.1):
    path = f"./checkpoints/{dataset_name}/{ckpt_name}/orbit_prior_{transf_name}.pt"
    raw = torch.load(path)["metrics"]                                  # [N, O]
    N, O = raw.shape

    nll_median = raw.median(dim=0).values.detach().cpu().numpy()       # [O]

    p = F.softmax(-raw / temperature, dim=-1)                          # [N, O]
    avg_target = p.mean(dim=0).detach().cpu().numpy()                  # [O]

    H = -(p * p.clamp_min(1e-8).log()).sum(-1)                         # [N]
    info = (math.log(O) - H).detach().cpu().numpy().clip(min=0)        # [N]

    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.size": 10,
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.linewidth": 0.6,
        "text.usetex": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(13.5, 4.6))
    ax1 = fig.add_subplot(1, 3, 1, projection="polar")
    ax2 = fig.add_subplot(1, 3, 2, projection="polar")
    ax3 = fig.add_subplot(1, 3, 3)

    cmap = mcolors.LinearSegmentedColormap.from_list("custom_red", ["blue", "white"])
    vmin, vmax = nll_median.min(), nll_median.max()

    _style_polar(ax1)
    preference = nll_median.max() - nll_median
    theta_s, pref_s = smooth_polar(preference)
    _, nll_s = smooth_polar(nll_median)
    _polar_curve(ax1, theta_s, pref_s, color_vals=nll_s,
                 cmap=cmap, vmin=vmin, vmax=vmax)
    ax1.set_title(r"Median NLL bias", pad=12, fontsize=11)

    _style_polar(ax2)
    theta_s2, dist_s2 = smooth_dist_normalized(avg_target)
    _, nll_s2 = smooth_polar(nll_median)
    _polar_curve(ax2, theta_s2, dist_s2, color_vals=nll_s2,
                 cmap=cmap, vmin=vmin, vmax=vmax)
    ax2.set_title(rf"$\mathrm{{mean}}_i\, p_i$, $T={temperature}$",
                  pad=12, fontsize=11)

    sm = plt.cm.ScalarMappable(cmap=cmap,
                                norm=mcolors.Normalize(vmin=vmin, vmax=vmax))
    cbar = fig.colorbar(sm, ax=[ax1, ax2], shrink=0.55, pad=0.08,
                        location="bottom")
    cbar.set_label("Negative Log-Likelihood", fontsize=10)
    cbar.outline.set_visible(False)

    ax3.hist(info, bins=50, range=(0, math.log(O)),
             color="steelblue", edgecolor="white", linewidth=0.4)
    ax3.axvline(info.mean(), color="black", linestyle="--", linewidth=1,
                label=rf"mean $= {info.mean():.3f}$")
    ax3.axvline(np.median(info), color="black", linestyle="-", linewidth=1,
                label=rf"median $= {np.median(info):.3f}$")
    ax3.axvline(math.log(O), color="gray", linestyle=":", linewidth=1,
                label=rf"$\log O = {math.log(O):.3f}$")
    ax3.set_xlabel(r"$\log O - H(p_i)$  [nats]")
    ax3.set_ylabel("count")
    ax3.set_yscale("log")
    ax3.set_title("Per-sample informativeness", fontsize=11)
    ax3.legend(frameon=False, fontsize=9, loc="upper right")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig


def correction_plot(images: torch.Tensor, corrected: torch.Tensor,
                    correct_vanilla: torch.Tensor, correct_transformed: torch.Tensor,
                    max_samples: int = 8) -> plt.Figure:
    B = min(images.shape[0], max_samples)
    images = images[:B].detach().cpu()
    corrected = corrected[:B].detach().cpu()
    correct_vanilla = correct_vanilla[:B].detach().cpu().bool()
    correct_transformed = correct_transformed[:B].detach().cpu().bool()

    fig, axes = plt.subplots(2, B, figsize=(1.4 * B, 2.9), squeeze=False)

    def _style(ax, is_correct):
        ax.set_xticks([])
        ax.set_yticks([])
        color = (0.1, 0.8, 0.2) if is_correct else (0.9, 0.1, 0.1)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(color)
            spine.set_linewidth(3)

    for b in range(B):
        img = images[b].permute(1, 2, 0).clamp(0, 1).numpy()
        cor = corrected[b].permute(1, 2, 0).clamp(0, 1).numpy()

        if img.shape[-1] == 1:
            img = img.repeat(3, axis=-1)
            cor = cor.repeat(3, axis=-1)

        axes[0, b].imshow(img)
        _style(axes[0, b], correct_vanilla[b].item())

        axes[1, b].imshow(cor)
        _style(axes[1, b], correct_transformed[b].item())

    axes[0, 0].set_ylabel('Original', rotation=90, labelpad=4, fontsize=12)
    axes[1, 0].set_ylabel('Corrected', rotation=90, labelpad=4, fontsize=12)

    fig.subplots_adjust(left=0.04, right=0.99, top=0.99, bottom=0.01, wspace=0.05, hspace=0.05)
    return fig


def _circle_crop(img: np.ndarray) -> np.ndarray:
    h, w   = img.shape[:2]
    cy, cx = h / 2, w / 2
    rgba   = np.dstack([img, np.ones((h, w), dtype=img.dtype)])
    Y, X   = np.ogrid[:h, :w]
    rgba[(X - cx) ** 2 + (Y - cy) ** 2 > min(cx, cy) ** 2, 3] = 0
    return rgba

def save_image_grid(tensor, filename="plot.png", nrow=8):
    grid = make_grid(tensor.detach().cpu(), nrow=nrow, normalize=True)
    plt.figure(figsize=(15, 15))
    plt.imshow(grid.permute(1, 2, 0).numpy())
    plt.axis('off')
    plt.savefig(filename, bbox_inches='tight', pad_inches=0)
    plt.close()

def extract_weights_biases(model):
    weights, biases = {}, {}
    for name, param in model.named_parameters():
        if 'weight' in name:
            weights[name] = param.data.cpu().numpy().flatten()
        elif 'bias' in name:
            biases[name] = param.data.cpu().numpy().flatten()
    return weights, biases

def save_weights_biases(model, epoch, save_dir='weight_stats'):
    os.makedirs(save_dir, exist_ok=True)
    weights, biases = extract_weights_biases(model)
    data = {'epoch': epoch, 'weights': weights, 'biases': biases}
    with open(f'{save_dir}/epoch_{epoch:04d}.pkl', 'wb') as f:
        pickle.dump(data, f)