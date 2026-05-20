import os
import pickle
import gc
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import glob
import matplotlib.pyplot as plt
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.stats import ttest_1samp

try:
    from .utils import resolve_data_folder
except ImportError:
    from utils import resolve_data_folder


folder = resolve_data_folder(default="./")


def _as_list(value: Union[str, Sequence[str], None]) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


def _merge_pickles(file_paths: Sequence[str]) -> Dict[str, Any]:
    """Merge pickle payloads by concatenating trial-like tensors."""
    merged: Dict[str, Any] = {}
    concat_keys = {"BF_An", "X", "contrast"}

    for path in file_paths:
        with open(path, "rb") as handle:
            data = pickle.load(handle)

        for key, value in data.items():
            if key in merged and key in concat_keys and isinstance(value, torch.Tensor):
                dim = -1 if value.ndim >= 3 else 0
                merged[key] = torch.cat([merged[key], value], dim=dim)
            elif key in merged and key in concat_keys and not isinstance(value, torch.Tensor):
                value_t = torch.as_tensor(value)
                dim = -1 if value_t.ndim >= 3 else 0
                merged[key] = torch.cat([torch.as_tensor(merged[key]), value_t], dim=dim)
            else:
                merged[key] = value

    for key in ["X", "contrast", "BF_An"]:
        if key in merged and not isinstance(merged[key], torch.Tensor):
            merged[key] = torch.as_tensor(merged[key])

    return merged


def _to_tensor(value: Any) -> torch.Tensor:
    return value if isinstance(value, torch.Tensor) else torch.as_tensor(value)


def _extract_bf_channels(bf: torch.Tensor, n_chans: Optional[int], mask: torch.Tensor) -> torch.Tensor:
    if bf.ndim < 4:
        return bf[:, :, mask] if bf.ndim == 3 else bf
    n = int(n_chans) if n_chans is not None else bf.shape[1]
    selected = bf[:, :n, :, mask]
    return selected.flatten(1, 2)


def _compute_bias_from_orientation(ori: torch.Tensor, ori_mod1: torch.Tensor) -> Dict[str, torch.Tensor]:
    ref = torch.arange(180, device=ori.device)[None, :]

    bias = (ori.angle() * 180 / (torch.pi * 2)) % 180 - ref
    bias[bias > 90] -= 180
    bias[bias < -90] += 180

    bias_mod1 = (ori_mod1.angle() * 180 / (torch.pi * 2)) % 180 - ref
    bias_mod1[bias_mod1 > 90] -= 180
    bias_mod1[bias_mod1 < -90] += 180

    return {
        "BF_An_bias": bias,
        "BF_An_bias_mod1": bias_mod1,
        "BF_An_complex": ori,
        "BF_An_complex_mod1": ori_mod1,
    }


def _build_subject_summary_from_pickles(
    file_paths: Sequence[str],
    from_win: int,
    until_win: Optional[int],
) -> Dict[str, Any]:
    accum: Dict[int, Dict[str, torch.Tensor]] = {}
    n_chans: Optional[int] = None
    nwin: Optional[int] = None

    for path in file_paths:
        with open(path, "rb") as handle:
            payload = pickle.load(handle)

        x = _to_tensor(payload["X"]).to(torch.long)
        contrast = _to_tensor(payload["contrast"])
        bf = payload.get("BF_An")
        if bf is None:
            del payload
            gc.collect()
            continue

        bf = _to_tensor(bf)
        n_chans = payload.get("n_chans", n_chans)

        end = bf.shape[0] if until_win is None else min(until_win, bf.shape[0])
        start = min(from_win, end)
        bf = bf[start:end]
        if bf.shape[0] == 0:
            del payload, bf
            gc.collect()
            continue

        file_nwin = int(bf.shape[0])
        if nwin is None:
            nwin = file_nwin
        else:
            nwin = min(nwin, file_nwin)

        if file_nwin != nwin:
            bf = bf[:nwin]

        unique_contrasts = contrast.unique()
        for uc in unique_contrasts:
            c_idx = int(uc.item())
            trial_mask = contrast == uc
            if trial_mask.sum() == 0:
                continue

            a = _extract_bf_channels(bf, n_chans, trial_mask)
            kernel = _complex_kernel(a.shape[1], a.device)
            com = (a * kernel[None, :, None]).mean(1)
            com_mod1 = torch.exp(1j * com.angle())

            if c_idx not in accum:
                accum[c_idx] = {
                    "sum_complex": torch.zeros((nwin, 180), dtype=torch.complex64),
                    "sum_complex_mod1": torch.zeros((nwin, 180), dtype=torch.complex64),
                    "count": torch.zeros(180, dtype=torch.float32),
                }

            target = accum[c_idx]
            if target["sum_complex"].shape[0] != nwin:
                target["sum_complex"] = target["sum_complex"][:nwin]
                target["sum_complex_mod1"] = target["sum_complex_mod1"][:nwin]

            x_c = x[trial_mask]
            for uo in range(180):
                ori_mask = x_c == uo
                if ori_mask.sum() == 0:
                    continue
                target["sum_complex"][:, uo] += com[:, ori_mask].sum(-1).cpu().to(torch.complex64)
                target["sum_complex_mod1"][:, uo] += com_mod1[:, ori_mask].sum(-1).cpu().to(torch.complex64)
                target["count"][uo] += float(ori_mask.sum().item())

        del payload, bf, x, contrast
        gc.collect()

    if nwin is None:
        raise ValueError("No BF_An payloads found in subject files")

    by_contrast: Dict[int, Dict[str, Any]] = {}
    for c_idx, target in accum.items():
        ori_cols: List[torch.Tensor] = []
        ori_mod1_cols: List[torch.Tensor] = []
        for uo in range(180):
            cnt = float(target["count"][uo].item())
            if cnt > 0:
                ori_cols.append(target["sum_complex"][:, uo] / cnt)
                ori_mod1_cols.append(target["sum_complex_mod1"][:, uo] / cnt)
            else:
                default_vec = torch.exp(1j * 2 * torch.pi * torch.tensor(uo / 180.0)).to(torch.complex64)
                ori_cols.append(default_vec.expand(nwin))
                ori_mod1_cols.append(default_vec.expand(nwin))

        ori = torch.stack(ori_cols, dim=-1)
        ori_mod1 = torch.stack(ori_mod1_cols, dim=-1)
        by_contrast[c_idx] = {
            "X": torch.empty(0, dtype=torch.long),
            "BF_An": None,
            "by_orientation": _compute_bias_from_orientation(ori, ori_mod1),
        }

    return {
        "by_contrast": by_contrast,
        "n_chans": n_chans,
        "nwin": nwin,
    }


class _PrecomputedDecoding:
    """Lightweight subject container with already-computed bias summaries."""

    def __init__(self, name: str, by_contrast: Dict[int, Dict[str, Any]], nwin: int, n_chans: Optional[int]) -> None:
        self.name = name
        self.by_contrast = by_contrast
        self.nwin = nwin
        self.n_chans = n_chans

    def process_grouped(self, sigma: float = 10) -> None:
        return


def _safe_min_shift(x: Optional[torch.Tensor], dim: int = 1) -> Optional[torch.Tensor]:
    if x is None:
        return None
    mins = x.min(dim=dim, keepdim=True).values
    return x - mins


def _complex_kernel(n: int, device: torch.device) -> torch.Tensor:
    return torch.exp(1j * (torch.arange(n, device=device) * 2 * torch.pi / 180.0))


def bias_with_precision(theta: torch.Tensor, stim_values: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Convert decoded complex orientations to stimulus-relative complex orientations."""
    if stim_values is None:
        view_shape = [180 if s == 180 else 1 for s in theta.shape]
        stim_values = torch.exp(1j * (torch.arange(180, device=theta.device) * 2 * torch.pi / 180.0)).view(view_shape)
    theta_unit = theta / theta.abs().clamp_min(1e-12)
    theta_unit_rel = theta_unit * stim_values.conj()
    return theta.abs() * theta_unit_rel


class decodings:
    """Container for one decoding result set with contrast grouping and plotting helpers."""

    def __init__(
        self,
        results: Union[str, Mapping[str, Any]],
        excl: Union[str, Sequence[str], None] = None,
        incl: Union[str, Sequence[str], None] = None,
        until_win: Optional[int] = None,
        data_folder: Optional[str] = None,
    ) -> None:
        self.excl = _as_list(excl)
        self.incl = _as_list(incl)
        self.data_folder = data_folder or folder
        self.by_contrast: Optional[Dict[int, Dict[str, Any]]] = None
        self.names: List[str] = []

        payload = self._load_results(results)

        self.name = results if isinstance(results, str) else "in_memory_results"
        self.exponent = payload.get("exponent")
        self.n_chans = payload.get("n_chans")

        bf_an = payload.get("BF_An")

        if bf_an is not None and not isinstance(bf_an, torch.Tensor):
            bf_an = torch.as_tensor(bf_an)

        max_win = bf_an.shape[0] if bf_an is not None else 0
        self.until_win = max_win if until_win is None else min(until_win, max_win)
        self.nwin = self.until_win

        x = payload.get("X")
        contrast = payload.get("contrast")
        if x is None or contrast is None:
            raise ValueError("results must include 'X' and 'contrast'")

        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x)
        if not isinstance(contrast, torch.Tensor):
            contrast = torch.as_tensor(contrast)

        self.all_trials = {
            "X": x,
            "contrast": contrast,
            "BF_An": bf_an[: self.until_win] if bf_an is not None else None,
        }

        self.group_by_contrast()

    def _load_results(self, results: Union[str, Mapping[str, Any]]) -> Dict[str, Any]:
        if isinstance(results, Mapping):
            return dict(results)

        files = sorted(
            f
            for f in glob.glob(os.path.join(self.data_folder, "**", "*.pkl"), recursive=True)
            if results in os.path.basename(f)
            and all(token in os.path.basename(f) for token in self.incl)
            and not any(token in os.path.basename(f) for token in self.excl)
        )

        if not files:
            raise FileNotFoundError(f"No .pkl files found containing '{results}'")

        self.names = [os.path.basename(f) for f in files]
        return _merge_pickles(files)

    def _extract_bf_by_design(self, bf: torch.Tensor, contrast_idx: int, mask: torch.Tensor) -> torch.Tensor:
        """Select BF channels for design-4 payloads and flatten channels x steps."""
        if bf.ndim < 4:
            return bf

        n = int(self.n_chans) if self.n_chans is not None else bf.shape[1]
        # Only design-4 format is supported: first n channel rows are the decoding channels.
        selected = bf[:, :n, :, mask]
        return selected.flatten(1, 2)

    def group_by_contrast(self) -> None:
        """Split all trials into per-contrast dictionaries."""
        contrast = self.all_trials["contrast"]
        unique = contrast.unique()

        grouped: Dict[int, Dict[str, Any]] = {}
        for i, uc in enumerate(unique):
            mask = contrast == uc
            bf = self.all_trials["BF_An"]

            grouped[i] = {
                "X": self.all_trials["X"][mask],
                "BF_An": self._extract_bf_by_design(bf, i, mask) if bf is not None else None,
            }

        self.by_contrast = grouped

    def _smooth_last_dim(self, x: torch.Tensor, sigma: float = 10) -> torch.Tensor:
        return torch.as_tensor(
            gaussian_filter1d(x.detach().cpu().numpy(), sigma=sigma, axis=-1, mode="wrap"),
            device=x.device,
            dtype=x.dtype,
        )

    def process_grouped(self, sigma: float = 10) -> None:
        """Compute BF complex representation and bias summaries for each contrast."""
        if self.by_contrast is None:
            return

        for _, group in self.by_contrast.items():
            by_orientation = group.setdefault("by_orientation", {})
            x = group["X"]

            a = group.get("BF_An")
            if a is None:
                continue

            kernel = _complex_kernel(a.shape[1], a.device)
            com = (a * kernel[None, :, None]).mean(1)
            group["BF_An_complex"] = com

            com_mod1 = torch.exp(1j * com.angle())
            ori_complex: List[torch.Tensor] = []
            ori_complex_mod1: List[torch.Tensor] = []

            for uo in range(180):
                mask = x == uo
                if mask.sum() == 0:
                    default_vec = torch.exp(1j * 2 * torch.pi * torch.tensor(uo / 180, device=com.device)).expand(com.shape[0])
                    ori_complex.append(default_vec)
                    ori_complex_mod1.append(default_vec)
                else:
                    ori_complex.append(com[:, mask].mean(-1))
                    ori_complex_mod1.append(com_mod1[:, mask].mean(-1))

            ori = torch.stack(ori_complex, dim=-1)
            ori_mod1 = torch.stack(ori_complex_mod1, dim=-1)

            by_orientation["BF_An_complex"] = ori
            by_orientation["BF_An_complex_mod1"] = ori_mod1

            self._store_bias_metrics(by_orientation, "BF_An", ori, ori_mod1, sigma)

    def _store_bias_metrics(
        self,
        by_orientation: Dict[str, torch.Tensor],
        flavour: str,
        ori: torch.Tensor,
        ori_mod1: torch.Tensor,
        sigma: float,
    ) -> None:
        ref = torch.arange(180, device=ori.device)[None, :]

        bias = (ori.angle() * 180 / (torch.pi * 2)) % 180 - ref
        bias[bias > 90] -= 180
        bias[bias < -90] += 180

        bias_mod1 = (ori_mod1.angle() * 180 / (torch.pi * 2)) % 180 - ref
        bias_mod1[bias_mod1 > 90] -= 180
        bias_mod1[bias_mod1 < -90] += 180

        bias_all_win = (ori.mean(0, keepdim=True).angle() * 180 / (torch.pi * 2)) % 180 - ref
        bias_all_win[bias_all_win > 90] -= 180
        bias_all_win[bias_all_win < -90] += 180

        bias_all_win_mod1 = (ori_mod1.mean(0, keepdim=True).angle() * 180 / (torch.pi * 2)) % 180 - ref
        bias_all_win_mod1[bias_all_win_mod1 > 90] -= 180
        bias_all_win_mod1[bias_all_win_mod1 < -90] += 180

        mod_all_win = ori.mean(0, keepdim=True).abs()

        by_orientation[f"{flavour}_bias"] = bias
        by_orientation[f"{flavour}_bias_mod1"] = bias_mod1
        by_orientation[f"{flavour}_bias_all_win"] = bias_all_win
        by_orientation[f"{flavour}_bias_all_win_mod1"] = bias_all_win_mod1
        by_orientation[f"{flavour}_modulus_all_win"] = mod_all_win

        by_orientation[f"{flavour}_bias_smoothed"] = self._smooth_last_dim(bias, sigma)
        by_orientation[f"{flavour}_bias_mod1_smoothed"] = self._smooth_last_dim(bias_mod1, sigma)
        by_orientation[f"{flavour}_bias_all_win_smoothed"] = self._smooth_last_dim(bias_all_win, sigma)
        by_orientation[f"{flavour}_bias_all_win_mod1_smoothed"] = self._smooth_last_dim(bias_all_win_mod1, sigma)
        by_orientation[f"{flavour}_modulus_all_win_smoothed"] = self._smooth_last_dim(mod_all_win, sigma)

    def plot_modulus(self, sigma: float = 10, width: float = 2.5, height: float = 2.0) -> None:
        self.process_grouped(sigma=sigma)
        if self.by_contrast is None:
            return

        plt.figure(figsize=(width, height))
        for contrast_idx, group in self.by_contrast.items():
            bo = group.get("by_orientation", {})
            key = "BF_An_modulus_all_win_smoothed"
            if key in bo:
                plt.plot(bo[key].squeeze(), label=f"contrast {contrast_idx}")
        plt.xlabel("Orientation (degrees)")
        plt.ylabel("Modulus")
        plt.grid(True, alpha=0.3)
        plt.title("BF_An mean")
        plt.tight_layout()

    def plot_bias(self, sigma: float = 10, width: float = 2.5, height: float = 2.0) -> None:
        self.process_grouped(sigma=sigma)
        if self.by_contrast is None:
            return

        plt.figure(figsize=(width, height))
        key = "BF_An_bias_all_win_mod1_smoothed"
        for contrast_idx, group in self.by_contrast.items():
            bo = group.get("by_orientation", {})
            if key in bo:
                plt.plot(bo[key].squeeze(), label=f"contrast {contrast_idx}")
        plt.xlabel("Orientation (degrees)")
        plt.ylabel("Bias (degrees)")
        plt.xticks([0, 45, 90, 135, 180])
        plt.grid(True, alpha=0.3)
        plt.title("BF_An bias")
        plt.tight_layout()


class group_decodings(decodings):
    """Aggregate multiple per-subject decoding files into one grouped object."""

    def __init__(
        self,
        results: str,
        in_filename: str = "",
        in_filename1: str = "",
        not_in_filename: str = "dummy",
        sigma: float = 5,
        excl: Union[str, Sequence[str], None] = None,
        excl_by_sub: Optional[Mapping[str, Sequence[str]]] = None,
        until_win: Optional[int] = None,
        from_win: int = 0,
        collate_by_block: bool = True,
        memory_safe_loading: bool = True,
        data_folder: Optional[str] = None,
    ) -> None:
        self.results_string = results
        self.from_win = from_win
        self.until_win = until_win
        self.excl_by_sub = excl_by_sub or {}

        excl_list = _as_list(excl)
        data_folder = data_folder or folder

        files = sorted(
            f
            for f in glob.glob(os.path.join(data_folder, "**", "*.pkl"), recursive=True)
            if results in os.path.basename(f)
            and in_filename in os.path.basename(f)
            and in_filename1 in os.path.basename(f)
            and not_in_filename not in os.path.basename(f)
            and not any(token in os.path.basename(f) for token in excl_list)
        )

        if not files:
            raise FileNotFoundError(f"No .pkl files found containing '{results}'")

        # group key: either subject+block prefix (13) or subject prefix (5)
        key_len = 13 if collate_by_block else 5
        grouped_paths: Dict[str, List[str]] = defaultdict(list)
        for path in files:
            base = os.path.basename(path)
            grouped_paths[base[:key_len]].append(path)

        self.subject_decodings: List[Any] = []
        for key in sorted(grouped_paths):
            if key[:5] in excl_list or key[:13] in excl_list:
                continue

            if memory_safe_loading:
                summary = _build_subject_summary_from_pickles(
                    grouped_paths[key],
                    from_win=from_win,
                    until_win=until_win,
                )
                obj = _PrecomputedDecoding(
                    name=key,
                    by_contrast=summary["by_contrast"],
                    nwin=summary["nwin"],
                    n_chans=summary["n_chans"],
                )
            else:
                merged = _merge_pickles(grouped_paths[key])
                obj = decodings(merged, until_win=until_win, data_folder=data_folder)
                obj.name = key

            self.subject_decodings.append(obj)

        if not self.subject_decodings:
            raise ValueError("No subjects remaining after filtering")

        if memory_safe_loading:
            self.data_folder = data_folder
            self.name = "group_precomputed"
            self.excl = excl_list
            self.incl = []
            self.n_chans = self.subject_decodings[0].n_chans
            self.nwin = min(s.nwin for s in self.subject_decodings)
            self.by_contrast = None
            self.all_trials = {
                "X": torch.empty(0, dtype=torch.long),
                "contrast": torch.empty(0, dtype=torch.long),
                "BF_An": None,
            }
        else:
            merged_group = self._merge_subjects(from_win=from_win, until_win=until_win)
            super().__init__(merged_group, until_win=None, data_folder=data_folder)
            self.process_grouped(sigma=sigma)

    def _merge_subjects(self, from_win: int, until_win: Optional[int]) -> Dict[str, Any]:
        x_all: List[torch.Tensor] = []
        c_all: List[torch.Tensor] = []
        bf_all: List[torch.Tensor] = []

        n_chans = self.subject_decodings[0].n_chans

        for subj in self.subject_decodings:
            x = subj.all_trials["X"]
            c = subj.all_trials["contrast"]
            bf = subj.all_trials.get("BF_An")

            end = subj.nwin if until_win is None else min(until_win, subj.nwin)
            if bf is not None:
                bf = bf[from_win:end]

            x_all.append(x)
            c_all.append(c)
            if bf is not None:
                bf_all.append(bf)

        merged: Dict[str, Any] = {
            "X": torch.cat(x_all, dim=0),
            "contrast": torch.cat(c_all, dim=0),
            "n_chans": n_chans,
            "design_matrix_ver": 4,
            "BF_An": torch.cat(bf_all, dim=-1) if bf_all else None,
        }
        return merged

    def plot_modulus_group(self, width: float = 2.5, height: float = 2.0) -> None:
        self.plot_modulus(width=width, height=height)

    def plot_bias_group(self, width: float = 2.5, height: float = 2.0, means_only: bool = False, **_: Any) -> None:
        # Keep compatibility with older caller signature.
        self.plot_bias(width=width, height=height)

    def plot_bias_by_window_group(
        self,
        sigma: float = 10,
        width: float = 2.8,
        height: float = 2.2,
        flavour: str = "BF_An",
        mod1: bool = True,
        attractive_bias: bool = False,
        show_sem: bool = True,
        absolute_bias: Optional[bool] = None,
    ) -> None:
        """Plot group bias across windows, averaging first within subject then across subjects.

        Each subject contributes one bias-vs-window curve per contrast by averaging
        across orientation bins. Group curves are the across-subject mean.
        """
        key = f"{flavour}_bias_mod1" if mod1 else f"{flavour}_bias"

        by_contrast_subject_curves: Dict[int, List[torch.Tensor]] = defaultdict(list)
        for subj in self.subject_decodings:
            subj.process_grouped(sigma=sigma)
            if subj.by_contrast is None:
                continue

            for contrast_idx, group in subj.by_contrast.items():
                bo = group.get("by_orientation", {})
                bias = bo.get(key)
                if bias is None:
                    continue

                # bias shape: [window, orientation]
                # Backward compatibility: map old absolute_bias argument to attractive_bias.
                if absolute_bias is not None:
                    attractive_bias = bool(absolute_bias)

                if attractive_bias:
                    x = torch.arange(bias.shape[-1], device=bias.device)
                    flip = (x < 45) | ((x > 90) & (x < 135))
                    sign = torch.ones(bias.shape[-1], device=bias.device, dtype=bias.dtype)
                    sign[flip] = -1
                    bias_curve = (bias * sign[None, :]).mean(-1)
                else:
                    bias_curve = bias.mean(-1)

                by_contrast_subject_curves[int(contrast_idx)].append(bias_curve.detach().cpu())

        if not by_contrast_subject_curves:
            raise ValueError(f"No subject bias data found for key '{key}'")

        plt.figure(figsize=(width, height))
        for contrast_idx in sorted(by_contrast_subject_curves):
            curves = torch.stack(by_contrast_subject_curves[contrast_idx], dim=0)
            mean_curve = curves.mean(0)
            x = torch.arange(mean_curve.shape[0]) + int(self.from_win)

            plt.plot(x.numpy(), mean_curve.numpy(), label=f"contrast {contrast_idx}")

            if show_sem and curves.shape[0] > 1:
                sem = curves.std(0, unbiased=False) / (curves.shape[0] ** 0.5)
                plt.fill_between(
                    x.numpy(),
                    (mean_curve - sem).numpy(),
                    (mean_curve + sem).numpy(),
                    alpha=0.2,
                )

        ylabel = "Attractive bias (degrees)" if attractive_bias else "Bias (degrees)"
        plt.xlabel("Window")
        plt.ylabel(ylabel)
        plt.grid(True, alpha=0.3)
        plt.title("Group bias by window")
        plt.legend(frameon=False)
        plt.tight_layout()

    def plot_bias_windows_group(
        self,
        sigma: float = 10,
        width: float = 3.0,
        height: float = 2.4,
        flavour: str = "BF_An",
        mod1: bool = True,
        contrast_idx: int = 0,
        windows: Optional[Sequence[int]] = None,
        n_windows: int = 6,
    ) -> None:
        """Plot group-averaged bias vs orientation for multiple windows.

        This view makes windows explicit by plotting one curve per selected
        window after averaging over subjects.
        """
        key = f"{flavour}_bias_mod1" if mod1 else f"{flavour}_bias"

        subject_biases: List[torch.Tensor] = []
        for subj in self.subject_decodings:
            subj.process_grouped(sigma=sigma)
            if subj.by_contrast is None or contrast_idx not in subj.by_contrast:
                continue
            bo = subj.by_contrast[contrast_idx].get("by_orientation", {})
            bias = bo.get(key)
            if bias is None:
                continue

            # Canonical shape is [window, orientation]. Keep orientation at dim -1.
            if bias.ndim == 1:
                bias = bias.unsqueeze(0)
            elif bias.shape[-1] != 180 and bias.shape[0] == 180:
                bias = bias.transpose(0, 1)

            subject_biases.append(bias.detach().cpu())

        if not subject_biases:
            raise ValueError(f"No subject bias data found for contrast {contrast_idx} and key '{key}'")

        stacked = torch.stack(subject_biases, dim=0)  # [subject, window, orientation]
        group_mean = stacked.mean(0)
        total_windows = group_mean.shape[0]

        if windows is None:
            count = max(1, min(n_windows, total_windows))
            windows_t = torch.linspace(0, total_windows - 1, steps=count)
            selected_windows = sorted({int(round(float(w))) for w in windows_t})
        else:
            selected_windows = sorted({int(w) for w in windows if 0 <= int(w) < total_windows})

        if not selected_windows:
            raise ValueError("No valid windows selected for plotting")

        x = torch.arange(group_mean.shape[-1])
        plt.figure(figsize=(width, height))
        for w in selected_windows:
            plt.plot(x.numpy(), group_mean[w].numpy(), label=f"win {w + int(self.from_win)}")

        plt.xlabel("Orientation (degrees)")
        plt.ylabel("Bias (degrees)")
        plt.xticks([0, 45, 90, 135, 180])
        plt.grid(True, alpha=0.3)
        plt.title(f"Group bias by window (contrast {contrast_idx})")
        plt.legend(frameon=False, ncol=2)
        plt.tight_layout()

    def plot_bias_windows_group_subplots(
        self,
        sigma: float = 10,
        width_per_plot: float = 2.0,
        height_per_plot: float = 1.8,
        flavour: str = "BF_An",
        mod1: bool = True,
        contrast_idx: int = 0,
        windows: Optional[Sequence[int]] = None,
        n_windows: int = 8,
        ncols: int = 4,
        linewidth: float = 0.9,
        window_average_radius: int = 0,
        orientation_smooth_sigma: float = 0.0,
    ) -> None:
        """Plot one selected window per subplot (group-averaged over subjects).

        Optionally average each plotted window with neighboring windows first,
        then smooth over orientation bins.
        """
        key = f"{flavour}_bias_mod1" if mod1 else f"{flavour}_bias"

        subject_biases: List[torch.Tensor] = []
        for subj in self.subject_decodings:
            subj.process_grouped(sigma=sigma)
            if subj.by_contrast is None or contrast_idx not in subj.by_contrast:
                continue
            bo = subj.by_contrast[contrast_idx].get("by_orientation", {})
            bias = bo.get(key)
            if bias is None:
                continue

            if bias.ndim == 1:
                bias = bias.unsqueeze(0)
            elif bias.shape[-1] != 180 and bias.shape[0] == 180:
                bias = bias.transpose(0, 1)

            subject_biases.append(bias.detach().cpu())

        if not subject_biases:
            raise ValueError(f"No subject bias data found for contrast {contrast_idx} and key '{key}'")

        stacked = torch.stack(subject_biases, dim=0)  # [subject, window, orientation]
        group_mean = stacked.mean(0)
        total_windows = group_mean.shape[0]

        if windows is None:
            count = max(1, min(n_windows, total_windows))
            windows_t = torch.linspace(0, total_windows - 1, steps=count)
            selected_windows = sorted({int(round(float(w))) for w in windows_t})
        else:
            selected_windows = sorted({int(w) for w in windows if 0 <= int(w) < total_windows})

        if not selected_windows:
            raise ValueError("No valid windows selected for plotting")

        ncols = max(1, int(ncols))
        nrows = (len(selected_windows) + ncols - 1) // ncols
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(width_per_plot * ncols, height_per_plot * nrows),
            sharex=True,
            sharey=True,
        )

        axes_arr = axes.ravel() if hasattr(axes, "ravel") else [axes]
        x = torch.arange(group_mean.shape[-1]).numpy()

        for ax, w in zip(axes_arr, selected_windows):
            if window_average_radius > 0:
                w0 = max(0, w - int(window_average_radius))
                w1 = min(total_windows, w + int(window_average_radius) + 1)
                curve = group_mean[w0:w1].mean(0)
            else:
                curve = group_mean[w]

            y = curve.numpy()
            if orientation_smooth_sigma > 0:
                y = gaussian_filter1d(y, sigma=orientation_smooth_sigma, axis=-1, mode="wrap")

            ax.plot(x, y, lw=linewidth)
            ax.set_title(f"win {w + int(self.from_win)}", fontsize=9)
            ax.grid(True, alpha=0.25)
            ax.set_xticks([0, 45, 90, 135, 180])

        for ax in axes_arr[len(selected_windows):]:
            ax.axis("off")

        fig.supxlabel("Orientation (degrees)")
        fig.supylabel("Bias (degrees)")
        fig.suptitle(f"Group bias: one window per subplot (contrast {contrast_idx})")
        fig.tight_layout()

    def ttest_bias(self, flavour: str = "BF_An", window: int = 10) -> List[float]:
        if self.by_contrast is None or 0 not in self.by_contrast or 1 not in self.by_contrast:
            raise ValueError("Need at least two contrast groups for t-test")

        b0 = self.by_contrast[0]["by_orientation"][f"{flavour}_bias_mod1"].squeeze().cpu().numpy()
        b1 = self.by_contrast[1]["by_orientation"][f"{flavour}_bias_mod1"].squeeze().cpu().numpy()

        pvals: List[float] = []
        for i in range(b0.shape[-1]):
            a0 = max(0, i - window // 2)
            a1 = min(b0.shape[-1], i + window // 2)
            delta = (b1[:, a0:a1] - b0[:, a0:a1]).flatten()
            _, p = ttest_1samp(delta, popmean=0, axis=0)
            pvals.append(float(p))
        return pvals
