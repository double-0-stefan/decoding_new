import gc
import os
import pickle
import sys
import time as time_module
from scipy.io import loadmat
import mne
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

try:
    from .utils import resolve_data_folder
except ImportError:
    from utils import resolve_data_folder

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def _set_compute_device(new_device):
    """Update the module-wide compute device used by decoding helpers."""
    global device
    device = torch.device(new_device)
    _log(f"Using compute device: {device}")
    return device


def _is_cuda_oom(exc):
    """Return True when an exception is a CUDA out-of-memory failure."""
    message = str(exc).lower()
    return "cuda" in message and "out of memory" in message

folder = resolve_data_folder(default="/scratch/SCWF00119/MEG/")


def load_mat(path):
    try:
        import importlib
        mat73 = importlib.import_module("mat73")
    except Exception:
        mat73 = None

    if mat73 is not None:
        try:
            return mat73.loadmat(path)
        except Exception:
            pass
    return loadmat(path)


def _log(*args, **kwargs):
    """Print helper that always flushes for real-time notebook streaming."""
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)


def _free_cuda_memory():
    """Run garbage collection and clear CUDA cache when available."""
    gc.collect()
    torch.cuda.empty_cache()




def ledoit_wolf_pytorch(X=None, S=None, n_samples=None):
    """Estimate covariance with Ledoit-Wolf shrinkage toward ``mu * I``.

    Args:
        X: Data matrix of shape ``(n_samples, n_features)``.
        S: Optional empirical covariance. Only used when ``X`` is None.
        n_samples: Sample count used with ``S`` when ``X`` is None.

    Returns:
        Tuple ``(shrunk_cov, shrinkage)``.
    """
    if X is not None:
        n, p = X.shape
        X_centered = X - X.mean(dim=0, keepdim=True)
        # Ledoit-Wolf is typically defined with empirical covariance normalized by n.
        S = (X_centered.T @ X_centered) / n
    else:
        if S is None or n_samples is None:
            raise ValueError("Provide X or both S and n_samples")
        n = n_samples
        p = S.shape[0]

    mu = torch.trace(S) / p
    target = mu * torch.eye(p, device=S.device, dtype=S.dtype)

    delta = S - target
    delta2 = (delta * delta).sum() / p

    if X is not None:
        # beta_hat = (1/(p*n)) * sum_i ||x_i x_i^T - S||_F^2
        x2 = (X_centered * X_centered).sum(dim=1)
        term1 = (x2 * x2).sum()
        SX = X_centered @ S
        term2 = 2.0 * (SX * X_centered).sum()
        frobS2 = (S * S).sum()
        beta_hat = (term1 - term2 + n * frobS2) / (p * n)
    else:
        # Without raw samples, fall back to no shrinkage (conservative).
        beta_hat = torch.zeros((), device=S.device, dtype=S.dtype)

    beta = torch.minimum(beta_hat, delta2)
    eps = torch.finfo(S.dtype).eps
    shrinkage = torch.where(delta2 > eps, beta / delta2, torch.ones_like(delta2))
    shrinkage = torch.clamp(shrinkage, 0, 1)

    shrunk_cov = shrinkage * target + (1 - shrinkage) * S
    return shrunk_cov, float(shrinkage.item())


def fastest_inverse(X, chol):
    """Compute a stable inverse for positive-definite matrices.

    Uses Cholesky decomposition when possible and progressively adds diagonal
    jitter if needed to recover positive-definiteness.

    Args:
        X: Matrix to invert.
        chol: Optional precomputed Cholesky factor of ``X``.

    Returns:
        Inverse of ``X``.
    """

    if chol is None:
        chol, info = torch.linalg.cholesky_ex(X)
    else:
        info = torch.tensor(0, device=X.device)
    i = -1
    if (info > 0).any():
        while (info > 0).any():
            i += 1
            X += torch.eye(X.shape[-1], device=X.device) * 1e-4
            chol, info = torch.linalg.cholesky_ex(X)
            if info.sum() == 0:
                # Invert via Cholesky factor so Xi is the matrix inverse, not X^{-T}X^{-1}.
                c = torch.linalg.inv(chol)
                Xi = c.transpose(-2, -1) @ c
                break
        if i > 10:
            _log(f'Warning: had to add {i*1e-4} to diagonal to make matrix PD')
    else:
        c = torch.linalg.inv(chol)
        Xi = c.transpose(-2, -1) @ c
    return Xi


def load_meg(files, tmin=None, tmax=None):

    Y, X, contrast, blocks = [], [], [], []
    for fi, f in enumerate(files):

        # Get included data
        data = mne.read_epochs(os.path.join(folder, f), preload=True)
        Y.append(torch.tensor(data.get_data(tmin=tmin,tmax=tmax), device='cpu', dtype=torch.float32).permute(1, 2, 0))
        
        meta = data.metadata
        X.append(torch.tensor(meta['orientation'].to_numpy(), device='cpu', dtype=torch.float32).flatten() - 1)
        contrast.append(torch.tensor(meta['contrast'].to_numpy(), device='cpu',dtype=torch.float32).flatten())
        blocks.append(torch.ones_like(X[-1], device='cpu', dtype=torch.long) * fi * 1000) # for crossvalidation purposes

    # hack for pilot data
    contrast = torch.cat(contrast)
    contrasts = contrast.unique()
    if len(contrasts) > 2:
        contrast[contrast == contrasts[0]] = 10_000
        contrast[contrast == contrasts[1]] = 10_000
        contrast[contrast == contrasts[2]] = 10_000
        contrast[contrast == contrasts[3]] = 20_000
        contrast[contrast == contrasts[4]] = 20_000
        contrast[contrast == contrasts[5]] = 20_000
    contrasts = contrast.unique()
    contrast[contrast == contrasts[0]] = 0
    contrast[contrast == contrasts[1]] = 1

    Y = torch.cat(Y, dim=-1)
    X = torch.cat(X)
    blocks = torch.cat(blocks)
    _log(f'load_meg: Y={Y.shape}, X={X.shape}, blocks={blocks.shape}')
    
    return Y, X, contrast, blocks


def analyze_meg(n_chans=30, kappa=30, n_folds=16, 
                n_orientation_bins_for_folds=16, n_steps=None, repeats=1,
                N=720, stride=720, tmin=0, tmax=None, to_win=None,
                ending='_epo.fif', beginning='', reverse_file_order=False,
                reserve=True,
                blocks_seperately=True):
    """Run the end-to-end MEG decoding workflow over files in the data folder.

    This orchestrates file discovery, per-participant grouping, time-windowing,
    optional resume-from-checkpoint behavior, and per-contrast decoding calls.

    Args:
        n_chans: Number of circular channels.
        kappa: Von Mises concentration parameter.
        n_folds: Number of cross-validation folds.
        n_orientation_bins_for_folds: Number of orientation bins for stratified folds.
        n_steps: Number of circular offsets; defaults to ``180 // n_chans``.
        repeats: Number of repeats per participant/group.
        N: Window length in samples.
        stride: Window stride in samples.
        tmin: Optional epoch start time in seconds.
        tmax: Optional epoch end time in seconds.
        to_win: Optional cap on number of windows to process.
        ending: Filename suffix filter.
        beginning: Filename prefix filter.
        reverse_file_order: Whether to process files in reverse sort order.
        reserve: Whether to write reservation markers before processing.
        blocks_seperately: Whether grouping key includes block id.
    """

    # Encourage immediate log visibility in notebook terminals/frontends.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True, write_through=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True, write_through=True)
    os.environ["PYTHONUNBUFFERED"] = "1"

    gc.enable()
    try:
        import importlib
        torch_dynamo = importlib.import_module("torch._dynamo")
        torch_dynamo.config.suppress_errors = True
        torch_dynamo.config.capture_scalar_outputs = True
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        os.environ["TORCH_LOGS"] = "+dynamo"
        os.environ["TORCHDYNAMO_VERBOSE"] = "0"
    except Exception:
        pass
    torch.set_float32_matmul_precision('high')

    files = sorted([f for f in os.listdir(folder) if f.endswith(ending) and f.startswith(beginning)])
    if reverse_file_order:
        files = files[::-1]

    if n_steps is None:
        n_steps = int(180 // n_chans)
    
    # Group files by participant (and block if specified)
    prefix_len = 30 if blocks_seperately else len('sub01')

    file_groups = {}
    for f in files:
        prefix = os.path.basename(f)[:prefix_len]
        file_groups.setdefault(prefix, []).append(f)

    for f in file_groups:
        savename = f + f'_chans{n_chans}_kappa{kappa}_steps{n_steps}_bins{n_orientation_bins_for_folds}_N{N}_{stride}_tmin{tmin}_tmax{tmax}_folds{n_folds}'

        _log(f'Analyzing participant: {f}')
        
        # reserve participant
        if os.path.isfile(savename + '_' + str(repeats) + '.txt'):
            _log('File reserved, skipping.')
            continue
        else:
            if reserve:
                with open(savename + '_' + str(repeats) + '.txt', 'w') as handle:
                    handle.write('Reserved')
        
        # load data
        if file_groups[f][0].endswith('.mat'):
            for g in file_groups[f]:              
                data = load_mat(folder + g)
                data = data['final']
                X = torch.tensor(data[0][0][1]).squeeze().to(torch.double)
                Y = torch.tensor(data[0][0][0]).permute(1,2,0).to(torch.double) #[trial, sensor, time]
                contrast = torch.zeros_like(X)
                blocks = torch.zeros_like(X)
                
        else:
            Y, X, contrast, blocks = load_meg(file_groups[f], tmin=tmin, tmax=tmax)
        _log(f'Data loaded: {Y.shape[0]} sensors, {Y.shape[-1]} trials, {Y.shape[1]} timepoints.')

        # work out windows
        hz = 250 if file_groups[f][0].endswith('.mat') else 1200
        startpoint, endpoint, e, win = [], [], 0, 0
        if hz == 250:
            tmin = 0.2 # files have 0.2s pre-stim
        t0 = 0 if tmin is None else int(tmin * hz)
        t1 = Y.shape[1] if tmax is None else int(tmax * hz)
        while e < t1:
            s = t0 + win * stride
            e = s +  N
            if e < t1:
                startpoint.append(s)
                endpoint.append(e)
                win += 1

        to_win = len(startpoint) if to_win is None else min(to_win, len(startpoint))
        _log(f'Number of windows: {to_win}')
        
        channels = torch.linspace(0, 180, n_chans + 1, device='cpu')[:-1]

        contrasts = contrast.unique()
        contrast[contrast == contrasts[0]] = 0
        if len(contrasts) > 1:
            contrast[contrast == contrasts[1]] = 1
        _log('###### Number of contrast groups: 1 ######')
        for r in range(repeats-1, repeats):
            _log(f'##### Repeat {r+1} of {repeats} #####')
            savename_ = savename + f'_{r}'
            output_file_decoding = savename_ + '.pkl'
            all_BF_An = decode(
                Y,
                X,
                contrast,
                blocks,
                to_win=to_win,
                startwin=0,
                startpoint=startpoint,
                endpoint=endpoint,
                channels=channels,
                n_chans=n_chans,
                kappa=kappa,
                n_folds=n_folds,
                n_orientation_bins_for_folds=n_orientation_bins_for_folds,
                n_steps=n_steps,
            )

            payload = {
                "BF_An": torch.stack(all_BF_An),
                "X": X.cpu(),
                "contrast": contrast.cpu(),
                "kappa": kappa,
                "n_chans": n_chans,
            }

            with open(output_file_decoding, "wb") as handle:
                pickle.dump(payload, handle)
            _log(f"Saved decoding results to {output_file_decoding}")
            
        del Y, X, contrast, blocks
        _free_cuda_memory()




def circ_dist(a, b):
    """
    Compute circular distance between two angles
    :param a: Angle 1
    :param b: Angle 2
    :return: Circular distance
    """

    if len(a.shape) > 1 or len(b.shape) > 1:
        print('Warning: circ_dist is not vectorized')
        return None

    # compare distances between two sets of angles
    if a.shape[0] > 1 and b.shape[0] > 1:
        a = a.unsqueeze(1)
        b = b.unsqueeze(0)
    return torch.minimum(torch.abs(a-b), torch.abs(180-(a-b).abs()))



def create_stratified_folds(X, n_folds, contrast, blocks, step=0, n_fold_bins=16):
    """
    Create orientation-aware stratified folds with block and contrast balancing.

    Args:
        X: Trial orientations in degrees.
        n_folds: Number of folds.
        contrast: Trial-wise contrast labels.
        blocks: Trial-wise block labels.
        step: Circular offset applied to the orientation bins.
        n_fold_bins: Number of circular orientation bins used for stratification.

    Returns:
        Train/test indices per fold and concatenated test-order indices.
    """
    
    centers = torch.arange(0, n_fold_bins) * (180 / n_fold_bins) + step
    centers[centers >= 180] -= 180
    orientation_bins = torch.empty_like(X, device='cpu')#, dtype=torch.long)
    for i in range(180):
        distances = circ_dist(torch.tensor([i]), centers)
        orientation_bins[X == i] = centers[torch.argmin(distances).to(torch.long)].to(torch.double)
    fold_labels = contrast.cpu() + orientation_bins.cpu() + blocks.cpu()
    
    # for labels involving decimals. assumes no two labels are within 1 degree of each other
    fold_labels = fold_labels.to(torch.long)
    
    random_state = torch.randint(low=0, high=2**32 - 1, size=(1,), dtype=torch.int64).item()
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    train_indices, test_indices = [], []

    for train_idx, test_idx in skf.split(np.zeros(len(fold_labels)), fold_labels):

        train_indices.append(torch.tensor(train_idx, device='cpu', dtype=torch.long))
        test_indices.append(torch.tensor(test_idx, device='cpu', dtype=torch.long))
    
    return train_indices, test_indices, torch.argsort(torch.cat(test_indices))



def prep_design(channels, step, X, kappa):

    '''
    Prepare design matrix for decoding.
    channels: preferred channel orientations
    step: step to shift channels by
    X: stimulus orientations for trials
    kappa: Von Mises concentration parameter
    '''

    channels = channels.to(device) + step
    channels[channels >= 180] -= 180
    n_trials = X.shape[0]

    # create design matrix    
    dist = torch.arange(180, device=device).unsqueeze(-1) - channels.unsqueeze(0)
    dist = torch.minimum(dist.abs(), (180 - dist.abs()).abs())
    basis_set = von_mises_tuning_curve(2*dist, kappa=kappa)
    stim_mask = torch.zeros((n_trials, 180), device=device)
    stim_mask[torch.arange(n_trials), X.to(torch.long)] = 1
    design = (stim_mask @ basis_set).T
    
    return basis_set, design


def von_mises_tuning_curve(x, kappa=4):
    # Ensure x is a tensor for device consistency if it's not already
    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x)

    assert x.abs().max() > 90 and x.abs().max() <= 180, 'max distance should be more than 90 degrees and less than or equal to 180 degrees'
    theta = torch.deg2rad(x)

    # Ensure kappa is a tensor and on the same device/dtype as x
    if not isinstance(kappa, torch.Tensor):
        kappa = torch.tensor(kappa, device=x.device, dtype=x.dtype)
    else:
        kappa = kappa.to(x.device, x.dtype)

    # Threshold for using the approximation
    large_kappa_threshold = 87

    # Check if kappa is above the threshold
    if kappa.max() > large_kappa_threshold:
        # For large kappa, use the approximation: exp(kappa * (cos(theta) - 1)) * sqrt(kappa / (2 * torch.pi))
        # This is computed in log-space to avoid overflow/underflow issues.
        log_result = kappa * (torch.cos(theta) - 1) + 0.5 * torch.log(kappa / (2 * torch.pi))
        result = torch.exp(log_result)
    else:
        # For smaller kappa values, use the original formula involving torch.special.i0
        result = torch.exp(kappa * torch.cos(theta)) / (2 * torch.pi * torch.special.i0(kappa))

    return result


def decode(Y, X, contrast, blocks, to_win=None,
           startwin=0, startpoint=None, endpoint=None,
           channels=None,
           n_chans=16, kappa=16, n_folds=16,
           n_orientation_bins_for_folds=16,
           n_steps=None):
    """Decode orientations over windows, steps, and folds.

    For each time window and circular offset step, this function builds
    stratified folds, fits beamformer parameters on training trials, and
    accumulates beamformer activity outputs.

    Args:
        Y: Sensor-by-time-by-trial tensor.
        X: Trial orientations.
        contrast: Trial-wise contrast labels.
        blocks: Trial-wise block labels.
        to_win: Number of windows to process.
        startwin: Starting window index.
        startpoint: Per-window start sample indices.
        endpoint: Per-window end sample indices.
        channels: Circular channel centers.
        n_chans: Number of circular channels.
        kappa: Von Mises concentration parameter.
        n_folds: Number of cross-validation folds.
        n_orientation_bins_for_folds: Number of bins for stratified fold labels.
        n_steps: Number of circular offset steps.

    Returns:
        List of per-window beamformer activity tensors.
    """

    all_BF_An = []

    for win in range(startwin, to_win):
        win_start = time_module.time()
        
        _log(f'Window {win+1} of {to_win}; kappa: {kappa}, n_chans: {n_chans}, n_folds: {n_folds}')
        y = Y[:, startpoint[win]:endpoint[win], :]
        # Normalize each sensor by its SD across all trials and timepoints.
        y_std = torch.std(y, dim=(1, -1), keepdim=True) # 1 sd value for each sensor, shape (n_sensors, 1, 1)
        y_std = torch.clamp(y_std, min=1e-10)  # Avoid division by zero
        y = y / y_std
        #flatten over sensors and timepoints
        y = y.flatten(0, 1)

        bfan_by_step = []
        step_count = 180 // n_chans if n_steps is None else n_steps
        step_size = 180 / (n_chans * step_count)
        for s in range(step_count):
            step = s * step_size

            train_indices, test_indices, order = create_stratified_folds(
                X,
                n_folds,
                contrast,
                blocks,
                step=step,
                n_fold_bins=n_orientation_bins_for_folds,
            )
            folds = list(zip(train_indices, test_indices))

            _, design = prep_design(channels, step, X, kappa)
            step_bfan_parts = []
            for fld, (train_trials, test_trials) in enumerate(folds):
                if fld == 0:
                    _log(f'Step {s+1}/{step_count}, {n_folds} folds: train={len(train_trials)}, test={len(test_trials)}')

                retried_on_cpu = False
                while True:
                    try:
                        y_test = y[:, test_trials].T.to(device)
                        y_train = y[:, train_trials].T.to(device)
                        design_train = design[:, train_trials]

                        bf = calculate_beamformer(
                            design_train.T.to(device),
                            y_train.T.to(device),
                        )
                        
                        activities = bf['W'] @ (y_test - bf['mY'].T).T
                        step_bfan_parts.append(activities.detach().cpu())

                        # Aggressive cleanup after fold completes
                        del y_test, y_train, design_train, bf
                        _free_cuda_memory()
                        break
                    except RuntimeError as exc:
                        if not retried_on_cpu and device.type == 'cuda' and _is_cuda_oom(exc):
                            mem_used = torch.cuda.memory_allocated(device) / 1e9
                            mem_total = torch.cuda.get_device_properties(device).total_memory / 1e9
                            _log(f'CUDA OOM during fold (GPU: {mem_used:.1f}GB / {mem_total:.1f}GB); retrying on CPU.')
                            _free_cuda_memory()
                            _set_compute_device('cpu')
                            retried_on_cpu = True
                            continue
                        raise

            ## order here is the ordering of folds, which is the same across steps, so we can reorder before stacking across steps.
            step_bfan = torch.cat(step_bfan_parts, dim=-1)[..., order]
            bfan_by_step.append(step_bfan)

        BF_An = torch.stack(bfan_by_step, dim=1)

        del y
        _free_cuda_memory()
        all_BF_An.append(BF_An)
    return all_BF_An


def calculate_beamformer(A, Y):
    """Fit beamformer weights from residual precision estimates.

    The beamformer is fit with Ledoit-Wolf covariance shrinkage and the
    resulting weights are rescaled by the usual denominator term.

    Args:
        A: Design matrix (n_design_terms, n_samples).
        Y: Response tensor (p, n_samples).
    Returns:
        Dict with keys: mY, L, P, W.
    """
    bf = {}
    # torch.linalg.lstsq requires matching dtype and device for A and Y.T.
    common_dtype = torch.promote_types(A.dtype, Y.dtype)
    if A.dtype != common_dtype:
        A = A.to(dtype=common_dtype)
    if Y.dtype != common_dtype or Y.device != A.device:
        Y = Y.to(device=A.device, dtype=common_dtype)

    mY = Y.mean(dim=-1, keepdim=True)
    bf['mY'] = mY
    Y = Y - mY

    L = torch.linalg.lstsq(A, Y.T).solution
    bf['L'] = L.clone().detach()

    y = (Y.T - A @ L).T

    cov, shrinkage = ledoit_wolf_pytorch(X=y.T)
    p_est = fastest_inverse(cov, chol=None)
    W = (p_est[None, :, :] @ L[:, :, None]).squeeze()

    bf["P"] = p_est

    # Scale weights
    denom = (W.unsqueeze(1) @ L.unsqueeze(-1)) / L.shape[-1]
    bf['W'] = W / denom.squeeze(-1)
    
    return bf