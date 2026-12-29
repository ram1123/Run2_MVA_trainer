"""
Train the ggH-category BDT (XGBoost, 4 folds, optional Optuna search) on stage-1 f1_0 parquet.
XGBoost uses device="cuda" when a GPU is visible (modules/workflow.py get_xgb_device), else CPU.
The training dataframe is cached under <load_path>/<year>/cached_training_df/ and reused.

How to run (from MVA_training/ggH_BDT, repo pixi default env; locally = CPU unless the session has a GPU):
    ../../run_in_pixi.sh default python my_trainer_withWeight_gpu.py --name <model> --year <year|all> \
        -load <stage1_output> [-param_search 1 --n_trials 21] [--massDeCorrStrat ...] [--negWgtHandling ...]
    On a Ray GPU: ray_train_bdt.py submit -- <same args> (see its header). train.sh holds the usual settings.
    --cache-only: build the cached training dataframe and exit (e.g. on a large-memory CPU session, so a
        64 GB Ray GPU worker only loads the cache and trains).
    --skip-existing-folds: final training (-param_search 0) only; folds whose model .pkl already exists in
        output/bdt_<name>_<year>/ are not retrained (resume after a lost Ray worker, same name/params).
    --jvm-event-veto: Run 3, drop events with a jet in a jet-veto-map region, for jet-mode stage-1 ntuples;
        JVMEventVeto must be in --name (and only then). It has its own cached training dataframe.

Example:
    cd MVA_training/ggH_BDT
    ../../run_in_pixi.sh default python my_trainer_withWeight_gpu.py --name Nov21_2026_FlatDist_ReWgtNormalized --year all \
        -load /work/projects/hmm/shar1172/hmm_ntuples/copperheadV1clean/Run3_nanoAODv15_FilterEvents_Nov21_Final_Syst_LumiSplit/stage1_output \
        -param_search 0 --massDeCorrStrat flatDist --negWgtHandling takeAbsWgts
"""
import argparse
import faulthandler
import glob
import os
import time

import awkward as ak
import dask_awkward as dak
import matplotlib.pyplot as plt
import mplhep as hep
import numpy as np
import pandas as pd
from distributed import Client
import json
from pathlib import Path

from rich import print

from modules.variables import training_features, training_samples

from modules.workflow import (
    classifier_train,
    convert2df,
    prepare_dataset,
    prepare_features,
)

from modules.utils import (
    JVM_LABEL_TAG,
    apply_gghChannelSelection,
    get_jvm_field,
    reweightMassToFlat,
    reweightMassToTargetDist_workflow,
    split_into_n_parts,
    PairNAnnhilateNegWgt_inChunks,
)
from modules.utils_logger import logger

plt.style.use(hep.style.CMS)

def get_cache_paths(save_path, year, negWgtHandling, mass_decorrelation_strat, jvm_event_veto=False):
    cache_dir = Path(save_path) / "cached_training_df"
    cache_dir.mkdir(parents=True, exist_ok=True)

    tag = f"{year}__negWgt-{negWgtHandling}__massDecorr-{mass_decorrelation_strat}"
    if jvm_event_veto:  # never share a cache between the two selections
        tag += f"__{JVM_LABEL_TAG}"
    parquet_path = cache_dir / f"training_df_{tag}.parquet"
    meta_path = cache_dir / f"training_df_{tag}.json"
    return parquet_path, meta_path


def save_cached_training_df(df, parquet_path, meta_path, extra_meta=None):
    df.to_parquet(parquet_path, index=False)

    meta = {
        "n_rows": int(len(df)),
        "columns": list(df.columns),
        "datasets": sorted(df["dataset"].unique().tolist()) if "dataset" in df.columns else [],
    }
    if extra_meta is not None:
        meta.update(extra_meta)

    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"[INFO] Saved cached dataframe to: {parquet_path}")
    print(f"[INFO] Saved cache metadata to: {meta_path}")


def load_cached_training_df(parquet_path, meta_path=None):
    print(f"[INFO] Loading cached dataframe from: {parquet_path}")
    df = pd.read_parquet(parquet_path)

    if meta_path is not None and os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            meta = json.load(f)
        print(f"[INFO] Cache metadata: n_rows={meta.get('n_rows')}, datasets={meta.get('datasets')}")

    return df


def prepare_features_from_df(df, features, variation="nominal"):
    features_var = []
    for trf in features:
        if "soft" in trf:
            variation_current = "nominal"
        else:
            variation_current = variation

        if f"{trf}_{variation_current}" in df.columns:
            features_var.append(f"{trf}_{variation_current}")
        elif trf in df.columns:
            features_var.append(trf)
        else:
            print(f"[WARN] Variable {trf} not found in cached dataframe columns!")
    return features_var


def normalize_year_label(year_value):
    if pd.isna(year_value):
        return "unknown"
    if isinstance(year_value, (np.integer, int)):
        return str(int(year_value))
    if isinstance(year_value, (np.floating, float)) and float(year_value).is_integer():
        return str(int(year_value))
    return str(year_value)


def build_year_one_hot_config(df, features, enable_one_hot):
    config = {
        "year_one_hot": {
            "enabled": False,
            "source_column": "year",
            "categories": [],
            "encoded_columns": [],
        }
    }
    updated_features = list(features)

    if (not enable_one_hot) or ("year" not in updated_features):
        return df, updated_features, config

    source_column = config["year_one_hot"]["source_column"]
    if source_column not in df.columns:
        raise KeyError(f"Cannot one-hot encode missing column: {source_column}")

    df = df.copy()
    normalized_years = df[source_column].map(normalize_year_label)
    categories = sorted(normalized_years.unique().tolist())
    encoded_columns = [f"year_{category}" for category in categories]

    for category, encoded_column in zip(categories, encoded_columns):
        df[encoded_column] = (normalized_years == category).astype(np.int8)

    updated_features = [feature for feature in updated_features if feature != "year"]
    updated_features.extend(encoded_columns)

    config["year_one_hot"] = {
        "enabled": True,
        "source_column": source_column,
        "categories": categories,
        "encoded_columns": encoded_columns,
    }
    return df, updated_features, config


def resolve_year_encoding_mode(year, requested_mode):
    if requested_mode == "auto":
        return "onehot" if year == "all" else "raw"
    return requested_mode


if __name__ == "__main__":
    faulthandler.enable()  # a native crash (e.g. in the Ray worker) then leaves a traceback in the log
    parser = argparse.ArgumentParser()
    parser.add_argument(
    "-y",
    "--year",
    dest="year",
    default="2018",
    action="store",
    help="Year to process (2016preVFP, 2016postVFP, 2017 or 2018)",
    )
    parser.add_argument(
        "-n",
        "--name",
        dest="name",
        default="test",
        action="store",
        help="Name of classifier",
    )
    parser.add_argument(
        "--vbf",
        dest="is_vbf",
        default=False, 
        action=argparse.BooleanOptionalAction,
        help="If true we filter out for VBF production mode category, if not, cut for ggH category",
    )
    parser.add_argument(
    "-load",
    "--load_path",
    dest="load_path",
    default="/depot/cms/users/yun79/results/stage1/DNN_test2/",
    action="store",
    help="Year to process (2016preVFP, 2016postVFP, 2017 or 2018)",
    )
    parser.add_argument(
    "-param_search",
    "--do_hyperparam_search",
    dest="do_hyperparam_search",
    type=int,
    default=0,
    # action="store",
    help="integer flag to do hyperparam search. If zero, then do not do it",
    )
    parser.add_argument(
        "--n_trials",
        "--n_trials",
        type=int,
        default=21,
        help="Number of trials for the Bayseian optimization",
    )
    parser.add_argument(
    "--massDeCorrStrat",
    dest="mass_decorrelation_strat",
    default="default",
    action="store",
    help="Dimuon mass decorrelation method for training. Available options are: default (do nothing), peking, targetZpeakMass, flatDist",
    )
    parser.add_argument(
    "--negWgtHandling",
    dest="negWgtHandling",
    default="pairAndAnnhilate",
    action="store",
    help="algorithm for handling the negative weight during training. The options are: pairAndAnnhilate, takeAbsWgts, removeNegWgts",
    )
    parser.add_argument(
        "--overwrite_cached_df",
        dest="overwrite_cached_df",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="If true, rebuild and overwrite the cached training dataframe.",
    )
    parser.add_argument(
        "--year_encoding",
        dest="year_encoding",
        choices=["auto", "raw", "onehot"],
        default="auto",
        action="store",
        help="How to encode the year input feature. 'auto' keeps one-hot for all-year training and raw year otherwise.",
    )
    # sized down for a Ray GPU worker (<= 64 GB) by ray_train_bdt.py
    parser.add_argument("--dask-workers", dest="dask_workers", type=int, default=10, help="local Dask workers for loading")
    parser.add_argument("--dask-memory-limit", dest="dask_memory_limit", default="25 GiB", help="memory limit per Dask worker")
    # build the cache on a big-memory CPU session, then train from it on a 64 GB Ray GPU worker
    parser.add_argument("--cache-only", dest="cache_only", action="store_true",
                        help="build/reuse the cached training dataframe and exit before training")
    # resume a final training whose Ray worker died: keep fold models already written by the same run
    parser.add_argument("--skip-existing-folds", dest="skip_existing_folds", action="store_true",
                        help="final training only: skip a fold whose <save_path>/<name>_<label>.pkl exists")
    parser.add_argument("--jvm-event-veto", "--jvm_event_veto", dest="jvm_event_veto", action="store_true",
                        help="Run 3: drop events with a jet in a jet-veto-map region; 'JVMEventVeto' must be in --name")
    sysargs = parser.parse_args()
    if sysargs.jvm_event_veto != (JVM_LABEL_TAG in sysargs.name):
        parser.error(f"'{JVM_LABEL_TAG}' must be in --name if and only if --jvm-event-veto is given (--name {sysargs.name})")
    year = sysargs.year
    name = sysargs.name
    negWgtHandling = sysargs.negWgtHandling
    resolved_year_encoding = resolve_year_encoding_mode(year, sysargs.year_encoding)
    # mass_decorrelation_strat = sysargs.mass_decorrelation_strat
    args = {
        "year": year,
        "name": name,
        "year_encoding": resolved_year_encoding,
        # "mass_decorrelation_strat": mass_decorrelation_strat,
        "do_massscan": False,
        "evaluate_allyears_dnn": False,
        "output_path": "output/trained_MVAs",
        "label": "",
        "feature_preprocessing": {},
        "skip_existing_folds": sysargs.skip_existing_folds,
        # "do_hyperparam_search": !(sysargs.do_hyperparam_search==0), # if zero, then do not do hyperparam search
    }
    do_hyperparam_search = (sysargs.do_hyperparam_search!=0) # if zero, then do not do hyperparam search
    print(f"do_hyperparam_search: {do_hyperparam_search}")
    start_time = time.time()

    save_path = f"output/bdt_{name}_{year}"
    save_bdt_skim_parquet_path = f"{sysargs.load_path}/{year}"
    os.makedirs(save_path, exist_ok=True)

    cache_parquet_path, cache_meta_path = get_cache_paths(
        save_path=save_bdt_skim_parquet_path,
        year=year,
        negWgtHandling=negWgtHandling,
        mass_decorrelation_strat=sysargs.mass_decorrelation_strat,
        jvm_event_veto=sysargs.jvm_event_veto,
    )

    # client =  Client(n_workers=31,  threads_per_worker=1, processes=True, memory_limit='12 GiB') 
    client =  Client(n_workers=sysargs.dask_workers,  threads_per_worker=1, processes=True, memory_limit=sysargs.dask_memory_limit)

    
    if year == "2016":
        load_path = f"{sysargs.load_path}/{year}*/f1_0" # copperheadV2
    elif year == "all":
        load_path = f"{sysargs.load_path}/*/f1_0" # copperheadV2
    else:
        load_path = f"{sysargs.load_path}/{year}/f1_0" # copperheadV2
        # load_path = f"{sysargs.load_path}/{year}/compacted" # copperheadV2
    print(f"load_path: {load_path}")
    sample_l = training_samples["background"] + training_samples["signal"]
    is_UL = True
    

    fields2load = [ 
            "dimuon_mass",
            "jj_mass_nominal",
            "jj_dEta_nominal",
            "jet1_pt_nominal",
            "nBtagLoose_nominal",
            "nBtagMedium_nominal",
            # "mmj1_dEta_nominal",
            # "mmj2_dEta_nominal",
            # "mmj1_dPhi_nominal",
            # "mmj2_dPhi_nominal",
            "wgt_nominal",
            "dimuon_ebe_mass_res",
            "event",
            "mu1_pt",
            "mu2_pt",
            "year",
            "njets_nominal",
        ] 

    
    fields2load = list(set(fields2load + training_features)) # remove redundancies
    # load data to memory using compute()
    
    
    training_features_prepared = training_features[:]  # default fallback

    if cache_parquet_path.exists() and (not sysargs.overwrite_cached_df):
        df_total = load_cached_training_df(cache_parquet_path, cache_meta_path)
        training_features_prepared = prepare_features_from_df(df_total, training_features)
    else:
        df_l = []
        print(f"sample_l: {sample_l}")
        print(f"training_features: {training_features}")
        print(f"load_path: {load_path}")

        for sample in sample_l:
            print(f"running sample {sample}")
            parquet_path = load_path + f"/{sample}/*/*.parquet"
            print(f"parquet_path: {parquet_path}")
            # vbf_powheg_herwig is a PS-alternative sample, not extra nominal VBF signal
            filelist_big = [f for f in glob.glob(parquet_path) if "/vbf_powheg_herwig/" not in f]

            # FIXME --------------------
            # print(f"===> year: {year}")
            # print(f"===> sysargs.load_path: {sysargs.load_path}")
            # if (year == "all") or (year == "2024"):
            #     if sample=="dyTo2L_M-50_incl": 
            #         load_path_exception = f"{sysargs.load_path}/2024/f1_0" 
            #         parquet_path = load_path_exception+f"/dyTo2Mu_M-50_aMCatNLO/*/*.parquet"
            #         filelist_big += glob.glob(parquet_path)

            jvm_field = get_jvm_field(filelist_big, sample) if sysargs.jvm_event_veto and filelist_big else None

            if "dy" in sample:
                n_parts = 4
            else:
                n_parts = 1
            filelist_l = split_into_n_parts(filelist_big, n_parts)

            for filelist in filelist_l:
                try:
                    if len(filelist) == 0:
                        print(f"[WARN] No parquet files found for {sample} at: {parquet_path}. Skipping.")
                        continue  # skip this sample                

                    zip_sample = dak.from_parquet(filelist)

                    fields2load_prepared = prepare_features(zip_sample, fields2load) # add variation to the name
                    if "vbf_tag_override" in zip_sample.fields:  # transformer-tagged inputs: ggH = ~tag
                        fields2load_prepared = fields2load_prepared + ["vbf_tag_override"]
                    if jvm_field is not None and jvm_field not in fields2load_prepared:
                        fields2load_prepared = fields2load_prepared + [jvm_field]
                    training_features_prepared = prepare_features(zip_sample, training_features) # do the same thing to training features

                    # print(f"fields2load after: {fields2load_prepared}")
                    zip_sample = ak.zip({
                        field: zip_sample[field] for field in fields2load_prepared
                    })
                    zip_sample = apply_gghChannelSelection(zip_sample, jvm_field)

                except Exception as error:
                    raise FileNotFoundError(f"Parquet for {sample} not found with error {error}. skipping!")

                df_sample = convert2df(zip_sample, sample)

                if negWgtHandling == "pairAndAnnhilate":
                    print("Applying pairAndAnnhilate!")
                    max_num_rows = 80_000
                    wgt_col = "wgt_nominal_orig"
                    df_sample = PairNAnnhilateNegWgt_inChunks(df_sample, max_num_rows=max_num_rows)
                    print(f"any neg wgts: {np.any(df_sample[wgt_col] < 0)}")

                elif negWgtHandling == "takeAbsWgts":
                    print("Applying takeAbsWgts!")
                    # do nothing convert2df already takes the absolute value of wgt_notminal_orig
                    pass

                elif negWgtHandling == "removeNegWgts":
                    print("Applying removeNegWgts!")
                    wgt_col = "wgt_nominal_orig"
                    wgt_filter = df_sample[wgt_col] >= 0
                    df_sample = df_sample[wgt_filter]
                    print(f"any neg wgts: {np.any(df_sample[wgt_col] < 0)}")

                else:
                    raise ValueError("Error: Unsupported negative weight handling method!")

                df_l.append(df_sample)

        if not df_l:
            raise FileNotFoundError(
                f"No parquet files were loaded for training from {load_path}. "
                "Check --load_path, year, and whether the stage1 output exists."
            )

        df_total = pd.concat(df_l, ignore_index=True)
        del df_l

        print(f"df_total.dataset.unique(): {df_total.dataset.unique()}")

        sig_datasets = training_samples["signal"]

        if sysargs.mass_decorrelation_strat == "peking":
            print("Peking decorrlation method!")
            df_total = reweightMassToFlat(df_total, sig_datasets, save_path)

        elif sysargs.mass_decorrelation_strat == "targetZpeakMass":
            print("targetZpeakMass decorrlation method!")
            df_total = reweightMassToTargetDist_workflow(df_total, sig_datasets, save_path)

        elif sysargs.mass_decorrelation_strat == "targetHpeakMass":
            print("targetHpeakMass decorrlation method!")
            dy_target_mass_centre = 125
            nbins = 20
            df_total = reweightMassToTargetDist_workflow(
                df_total, sig_datasets, save_path,
                nbins=nbins, target_mass_centre=dy_target_mass_centre
            )

        elif sysargs.mass_decorrelation_strat == "targetHsidebandMass":
            print("targetHpeakMass decorrlation method!")
            dy_target_mass_centre = 105
            nbins = 40
            df_total = reweightMassToTargetDist_workflow(
                df_total, sig_datasets, save_path,
                nbins=nbins, target_mass_centre=dy_target_mass_centre
            )

        elif sysargs.mass_decorrelation_strat == "flatDist":
            print("flatDist decorrlation method!")
            dy_target_mass_centre = "flat"
            df_total = reweightMassToTargetDist_workflow(
                df_total, sig_datasets, save_path,
                target_mass_centre=dy_target_mass_centre
            )

        elif sysargs.mass_decorrelation_strat == "sinusoidalDist":
            print("sinusoidal decorrlation method!")
            dy_target_mass_centre = "sinusoidal"
            df_total = reweightMassToTargetDist_workflow(
                df_total, sig_datasets, save_path,
                target_mass_centre=dy_target_mass_centre
            )

        save_cached_training_df(
            df_total,
            cache_parquet_path,
            cache_meta_path,
            extra_meta={
                "year": year,
                "negWgtHandling": negWgtHandling,
                "mass_decorrelation_strat": sysargs.mass_decorrelation_strat,
                "training_features": training_features_prepared,
                "jvm_event_veto": sysargs.jvm_event_veto,
            },
        )

    if sysargs.cache_only:
        print(f"[INFO] --cache-only: training dataframe cached at {cache_parquet_path} ({len(df_total)} rows); exiting")
        client.close()
        raise SystemExit(0)

    do_one_hot_encode = resolved_year_encoding == "onehot"
    df_total, training_features_encoded, feature_preprocessing = build_year_one_hot_config(
        df_total,
        training_features,
        enable_one_hot=do_one_hot_encode,
    )
    args["feature_preprocessing"] = feature_preprocessing
    print(f"requested year_encoding: {sysargs.year_encoding}")
    print(f"resolved year_encoding: {resolved_year_encoding}")
    print(f"feature_preprocessing: {feature_preprocessing}")

    
    # apply random shuffle, so that signal and bkg samples get mixed up well
    random_seed_val = 125
    df_total = df_total.sample(frac=1, random_state=random_seed_val)
    # print(f"df_total after shuffle: {df_total}")
    

    
    # print(f"df_total: {df_total}")
    print("starting prepare_dataset")
    df_total = prepare_dataset(df_total, training_samples)
    print("prepare_dataset done")
    print(f"df_total.columns: {df_total.columns}")

    training_features_prepared = prepare_features_from_df(df_total, training_features_encoded)
    if not training_features_prepared:
        raise RuntimeError("No training features could be resolved from the training dataframe schema.")
    classifier_train(df_total, args, training_samples, training_features_prepared, random_seed_val, save_path, do_hyperparam_search=do_hyperparam_search, n_trials=sysargs.n_trials)
    # evaluation(df_total, args)
    #df.to_pickle('/depot/cms/hmm/purohita/coffea/eval_dataset.pickle')
    runtime = int(time.time()-start_time)
    print(f"Success! run time is {runtime} seconds")
