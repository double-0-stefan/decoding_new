import os
import pickle

import mne
import numpy as np
from mne.io import read_raw_ctf
from mne.preprocessing import ICA

# remember to copy polhemus file into each dataset folder

try:
    from .utils import resolve_data_folder
except ImportError:
    from utils import resolve_data_folder


DEFAULT_DATA_FOLDER = "/scratch/c.c1737971/MEG/"
DEFAULT_ICA_COMPONENTS = 100


def _resolve_base_folder() -> str:
    return resolve_data_folder(default=DEFAULT_DATA_FOLDER)


def _list_ds_folders(folder: str, startswith: str = "") -> list[str]:
    if not os.path.isdir(folder):
        return []
    return sorted([f for f in os.listdir(folder) if f.endswith(".ds") and f.startswith(startswith)])


def _meg_posterior_picks(raw: mne.io.BaseRaw) -> list[str]:
    return [ch for ch in raw.ch_names if ch.startswith("M") and (ch[2] == "P" or ch[2] == "O")]


def _build_event_metadata(events_all: np.ndarray, tmin: float, tmax: float, sfreq: float):
    event_type = np.unique(events_all[:, 2])
    event_id_contrast = {f"contrast_{event}": event for event in event_type if event > 200}

    metadata, events, event_id = mne.epochs.make_metadata(
        events=events_all,
        event_id=event_id_contrast,
        tmin=tmin,
        tmax=tmax,
        sfreq=sfreq,
        row_events=list(event_id_contrast.keys()),
    )
    metadata["orientation"] = events_all[events_all[:, 2] < 181, 2]
    metadata["contrast"] = events_all[events_all[:, 2] > 200, 2]
    return metadata, events, event_id, event_id_contrast


def _reserve_file(path: str) -> None:
    with open(path, "wb") as handle:
        pickle.dump("reserved", handle)




def drop_raw(show_posterior_only=True, subfolder="", startswith=""):

    base_folder = _resolve_base_folder()
    folder = os.path.join(base_folder, subfolder) if subfolder else base_folder
    ds_folders = _list_ds_folders(folder, startswith=startswith)
 
    # print = Report('report_epoch')
    print(ds_folders)
    for ds_name in ds_folders:

        raw = read_raw_ctf(os.path.join(folder, ds_name), preload=False)
        savename = os.path.join(folder, ds_name.rstrip('.ds') + '-annotations.csv')
        if os.path.exists(savename):
            print(savename + ' already exists...')
            # annotations = mne.read_annotations(savename)
            # raw.set_annotations(annotations)
            continue
        
        picks = _meg_posterior_picks(raw)
        if show_posterior_only:
            raw = raw.pick(picks=picks) 
        raw.load_data()
        freqs = np.arange(50, int(raw.info["sfreq"]/2), 50)
        raw.filter(l_freq=1, h_freq=None)
        raw.notch_filter(freqs=freqs, trans_bandwidth=0.25, notch_widths=0.25)

        # upsample if necessary for the few recorded at 600Hz
        if raw.info["sfreq"] < 1000:
            raw.resample(1200)

        scalings = dict(mag=2.5e-13)

        raw.plot(start=0, duration=40,block=True, n_channels=100, scalings=scalings)
        print(raw.annotations)
        raw.annotations.save(savename, overwrite=True)




def ica(n_components=DEFAULT_ICA_COMPONENTS, startswith=""):

    base_folder = _resolve_base_folder()
    raw_folder = os.path.join(base_folder, "raw")
    ds_folders = _list_ds_folders(raw_folder, startswith=startswith)
    print(ds_folders)
    # noise = read_raw_ctf(folder + 'noise_Noise_20250303_01.ds', preload=True)
    
    for ds_name in reversed(ds_folders):
        print(ds_name)
        ann = os.path.join(raw_folder, ds_name.rstrip('.ds') + '-annotations.csv')
        ica_fname = os.path.join(raw_folder, ds_name.rstrip('.ds') + '-picard-ann-ica' +  str(n_components) + '.fif') #+  str(n_components)
        try:
            annotations = mne.read_annotations(ann)
        except Exception:
            print(f"No annotations found for {ds_name}")
            continue
        
        if os.path.exists(ica_fname):
            print(f"{ica_fname} already exists. Skipping...")
            continue
        # reserve file
        _reserve_file(ica_fname)

        raw = read_raw_ctf(os.path.join(raw_folder, ds_name), preload=True)
        raw.set_channel_types({"UPPT001": "stim"})
        if annotations is not None:
            raw.set_annotations(annotations)
            print(raw.annotations)
        
        # raw = mne.concatenate_raws([raw, noise], preload=True, on_mismatch='warn', verbose=100)

        # high-pass filter
        raw.filter(l_freq=1, h_freq=None)

        ica = ICA(max_iter=1000, verbose=True, method='picard', fit_params=dict(extended=True), n_components=n_components)
        ica.fit(raw, verbose='INFO', reject_by_annotation=True)
        explained_var_ratio = ica.get_explained_variance_ratio(raw)
        for channel_type, ratio in explained_var_ratio.items():
            print(f"Fraction of {channel_type} variance explained by all components: {ratio}")

        print('ICA completed in ' + str(ica.n_iter_) + ' iterations')
        ica.save(ica_fname, overwrite=True)


def epoch(tmin=0, tmax=0.65, sfreq=None, reverse=False, startswith=""):

    base_folder = _resolve_base_folder()
    candidate_folders = [base_folder, os.path.join(base_folder, 'raw')]
    folder = candidate_folders[0]
    ds_folders = []
    for candidate in candidate_folders:
        found = _list_ds_folders(candidate, startswith=startswith)
        if found:
            folder = candidate
            ds_folders = found
            break

    if reverse:
        ds_folders = list(reversed(ds_folders))

    for i, ds_name in enumerate(ds_folders):

        name = os.path.join(folder, ds_name.rstrip('.ds'))

        # work out savename if i == 0
        if i == 0:
            raw = read_raw_ctf(os.path.join(folder, ds_name), preload=True)
            picks = [100]
            events_all = mne.find_events(raw, stim_channel="UPPT001", shortest_event=0, output='offset')
            events_all = events_all[events_all[:,1] == 0]
            
            if sfreq is None and raw.info["sfreq"] < 1200:
                raw.resample(1200)

            metadata, events, _, event_id_contrast = _build_event_metadata(
                events_all,
                tmin=tmin,
                tmax=tmax,
                sfreq=raw.info["sfreq"],
            )
            epochs = mne.Epochs(raw, events, event_id=event_id_contrast, tmin=tmin, tmax=tmax, 
                            reject=None, flat=None, reject_by_annotation=True, detrend=0, baseline=(None,None),
                            metadata=metadata, picks=picks,preload=True)
            if sfreq is not None:
                epochs.resample(sfreq, npad='auto',method="polyphase")
            length = str(epochs.get_data().shape[-1])

        # just use subID
        savename = os.path.join(
            folder,
            'sub' + ds_name[:3] + 'block' + ds_name.rstrip('.ds')[-2:] + '_' + length + '_' + str(tmin).replace('.', 'p').replace('-', 'm') + '_' + str(tmax).replace('.', 'p').replace('-', 'm') + '_epo.fif',
        )
        print(savename)
        
        if os.path.exists(savename):
            print(savename + ' already exists. Skipping epoching...')
            continue
        print('Processing ' + savename)
            
        # other reasons to skip epoching
        ann = os.path.join(folder, ds_name.rstrip('.ds') + '-annotations.csv')
        if not os.path.exists(ann):
            print(ann + ' does not exist. Skipping epoching...')
            continue
        n_components = DEFAULT_ICA_COMPONENTS
        ica_fname = name + '-picard-ann-ica' + str(n_components) + '.fif'
        if not os.path.exists(ica_fname):
            print(ica_fname + ' does not exist. Skipping epoching...')
            continue
        ica = mne.preprocessing.read_ica(ica_fname)
        if len(ica.exclude) == 0:
            print(ica_fname + ' has no components to exclude. Skipping epoching...')
            continue
        # reserve file
        _reserve_file(savename)
        
        raw = read_raw_ctf(os.path.join(folder, ds_name), preload=True)
        raw.set_channel_types({"UPPT001": "stim"})

        events_all = mne.find_events(raw, stim_channel="UPPT001", shortest_event=0, output='offset')
        
        events_all = events_all[events_all[:,1] == 0]

        # Load and apply ICA, filtering
        freqs = np.arange(50, int(raw.info["sfreq"]/2), 50)
        raw.filter(l_freq=1, h_freq=None)
        
        # upsample if necessary for the few recorded at 600Hz
        if raw.info["sfreq"] < 1200:
            raw.resample(1200)
        
        ica.apply(raw)
        raw.notch_filter(freqs=freqs, trans_bandwidth=0.25, notch_widths=0.25)
        picks = _meg_posterior_picks(raw)

        annotations = mne.read_annotations(ann)
        raw.set_annotations(annotations)

        if sfreq is not None:
            raw.resample(sfreq, npad='auto',method="polyphase")

        metadata, events, _, event_id_contrast = _build_event_metadata(
            events_all,
            tmin=tmin,
            tmax=tmax,
            sfreq=raw.info["sfreq"],
        )
        # Save metadata to PKL alongside the epochs file
        meta_path = savename.rstrip('.fif') + '_all_metadata.pkl'
        metadata.to_pickle(meta_path)
        print(f"Saved metadata: {meta_path}")

        epochs = mne.Epochs(raw, events, event_id=event_id_contrast, tmin=tmin, tmax=tmax, 
                        reject=None, flat=None, reject_by_annotation=True, detrend=0, baseline=(None,None),
                        metadata=metadata, picks=picks, preload=True)

        if sfreq is not None:
            epochs.resample(sfreq, npad='auto',method="polyphase")

        epochs.save(savename, overwrite=True)

        del raw, epochs