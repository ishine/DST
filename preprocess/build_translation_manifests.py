from glob import glob
import argparse
from collections import defaultdict, Counter
from itertools import combinations, product, groupby
from pathlib import Path
import os
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
import numpy as np
import random
from shutil import copy
from subprocess import check_call

np.random.seed(42)
random.seed(42)


def get_fname(s):
    return s.split("\t")[0]

def get_emotion(s):
    return get_fname(s).split("_")[0].split("/")[1].lower()

def get_utt_id(s):
    return s.split("/")[-1].split(".")[0]

def dedup(seq):
    """ >> remove_repetitions("1 2 2 3 100 2 2 1")
    '1 2 3 100 2 1' """
    seq = seq.strip().split(" ")
    result = seq[:1]
    reps = []
    rep_counter = 1
    for k in seq[1:]:
        if k != result[-1]:
            result += [k]
            reps += [rep_counter]
            rep_counter = 1
        else:
            rep_counter += 1
    reps += [rep_counter]
    assert len(reps) == len(result) and sum(reps) == len(seq)
    return " ".join(result) + "\n" #, reps

def remove_under_k(seq, k):
    """ remove tokens that repeat less then k times in a row
    >> remove_under_k("a a a a b c c c", 1) ==> a a a a c c c """
    seq = seq.strip().split(" ")
    result = []

    freqs = [(k,len(list(g))) for k, g in groupby(seq)]
    for c, f in freqs:
        if f > k:
            result += [c for _ in range(f)]
    return " ".join(result) + "\n" #, reps


def call(cmd):
    print(cmd)
    check_call(cmd, shell=True)



def translation_preprocess(path, src_lang, trg_lang, dict, only_train=False):
    special_tokens = "<unk>,<pad>,<eos>,<bos>,<mask>"
    bin = 'fairseq-preprocess'
    cmd = [
        bin,
        f'--source-lang {src_lang} --target-lang {trg_lang}',
        f'--trainpref {path}/train',
        f'--destdir {path}/tokenized',
        '--workers 40',
    ]
    if not only_train:
        cmd += [f'--validpref {path}/valid --testpref {path}/test']
    if dict != "":
        cmd += [
            f'--srcdict {dict}',
            f'--tgtdict {dict}',
        ]
    cmd = " ".join(cmd)
    call(cmd)


def load_tokens(path):
    assert path.exists()
    tokens_lines = open(path, "r").readlines()
    root, tokens_lines = tokens_lines[0], tokens_lines[1:]
    path_lines = [l.split("|")[0] for l in tokens_lines]
    tokens_lines = [l.split("|")[1] for l in tokens_lines]
    return root, path_lines, tokens_lines


def main():
    desc = """
    this script takes as input .tsv and .km files for EMOV dataset, and a pairs of emotions.
    it generates parallel .tsv and .km files for these emotions. for exmaple:
    ❯ python build_translation_manifests.py \
            data/spanish/tokens.txt \
            data/american_arctic/tokens.txt \
            ~/tmp/emov_pairs \
            --dedup --shuffle --dry-run
    """
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument("src_data", type=Path, help="path to a dir containing .txt files with the data")
    parser.add_argument("tgt_data", type=Path, help="path to a dir containing .txt files with the data")
    parser.add_argument("output_path", type=Path, help="output directory with the manifests will be created")
    parser.add_argument("-dd", "--dedup", action='store_true', help="remove repeated tokens (example: 'aaabc=>abc')")
    parser.add_argument("-sh", "--shuffle", action='store_true', help="shuffle the data")
    parser.add_argument("-ae", "--autoencode", action='store_true', help="include training pairs from the same emotion (this includes examples of the same sentence uttered by different people and examples where the src and trg are the exact same seq)")
    parser.add_argument("-dr", "--dry-run", action='store_true', help="don't write anything to disk", default=False)
    parser.add_argument("--dict", default="data/dict.txt", help="")
    args = parser.parse_args()
    
    ACCENTS = ["spanish", "american"]
    SRC_SPEAKERS = ["EBVS", "ERMS", "MBMPS", "NJS"]
    TGT_SPEAKERS = ["BDL", "CLB", "RMS", "SLT"]
    SRC_ACCENT = "spanish"
    TRG_ACCENT = "american"

    suffix = ""
    if args.dedup: suffix += "_dedup"
    translation_suffix = ""
    if args.autoencode: translation_suffix += "_autoencode"

    translation_dir = Path(args.output_path) / ("translation" + suffix + translation_suffix)
    os.makedirs(translation_dir, exist_ok=True)
    

    ####### SPLIT THE DATA
    src_root, src_tsv_lines, src_km_lines = load_tokens(path = args.src_data)
    tgt_root, tgt_tsv_lines, tgt_km_lines = load_tokens(path = args.tgt_data)

    # Get unique utterance ids
    src_utt_ids = [get_utt_id(l) for l in src_tsv_lines]
    tgt_utt_ids = [get_utt_id(l) for l in tgt_tsv_lines]
    src_utt_ids = list(set(src_utt_ids))
    tgt_utt_ids = list(set(tgt_utt_ids))
    intersection_utt_ids = set(src_utt_ids).intersection(set(tgt_utt_ids))
    print(f"intersection of utterance ids: {len(intersection_utt_ids)}")

    # Split the data
    utt_ids_train, utt_ids_test, _, _ = train_test_split(list(intersection_utt_ids), list(intersection_utt_ids), test_size=0.05, random_state=42)
    utt_ids_train, utt_ids_valid, _, _ = train_test_split(utt_ids_train, utt_ids_train, test_size=0.05, random_state=42)

    # Filter the data
    src_tsv_lines_train, src_tsv_lines_valid, src_tsv_lines_test = [], [], []


    for split, utt_ids in zip(["train", "valid", "test"], [utt_ids_train, utt_ids_valid, utt_ids_test]):
        print("---")
        print(split)

        src_tsv, tgt_tsv, src_km, tgt_km = [], [], [], []

        spkr2utts = defaultdict(lambda: defaultdict(int))
        for i, tsv_line in enumerate(tgt_tsv_lines):
            utt_id = get_utt_id(tsv_line)
            if utt_id in utt_ids:
                speaker = tsv_line.split("/")[0]
                assert speaker in TGT_SPEAKERS, "unknown speaker!"
                spkr2utts[speaker][utt_id] = i

        # print(spkr2utts)

        if args.autoencode:
            for speaker, src_utt_ids in spkr2utts.items():
                for utt_id, idx in src_utt_ids.items():
                    for speaker_tgt, utt_ids_tgt in spkr2utts.items():
                        if speaker != speaker_tgt:
                            if utt_id in utt_ids_tgt:
                                src_tsv.append(tgt_tsv_lines[idx])
                                tgt_tsv.append(tgt_tsv_lines[utt_ids_tgt[utt_id]])
                                src_km.append(tgt_km_lines[idx])
                                tgt_km.append(tgt_km_lines[utt_ids_tgt[utt_id]])

        src_sprk2utts = defaultdict(lambda: defaultdict(int))
        for i, tsv_line in enumerate(src_tsv_lines):
            utt_id = get_utt_id(tsv_line)
            if utt_id in utt_ids:
                speaker = tsv_line.split("/")[0]
                assert speaker in SRC_SPEAKERS, "unknown speaker!"
                src_sprk2utts[speaker][utt_id] = i
        
        for speaker, src_utt_ids in src_sprk2utts.items():
            for utt_id, idx in src_utt_ids.items():
                for speaker_tgt, utt_ids_tgt in spkr2utts.items():
                    if utt_id in utt_ids_tgt:
                        src_tsv.append(src_tsv_lines[idx])
                        tgt_tsv.append(tgt_tsv_lines[utt_ids_tgt[utt_id]])
                        src_km.append(src_km_lines[idx])
                        tgt_km.append(tgt_km_lines[utt_ids_tgt[utt_id]])

        
        assert len(src_tsv) == len(tgt_tsv) == len(src_km) == len(tgt_km)
        print(f"{len(src_tsv)} pairs")

        if len(src_tsv) == 0:
            raise Exception("ERROR: generated 0 pairs!")

        if args.shuffle:
            src_tsv, tgt_tsv, src_km, tgt_km = shuffle(src_tsv, tgt_tsv, src_km, tgt_km, random_state=42)

        if args.dry_run: continue

        # create files
        os.makedirs(translation_dir / f"{SRC_ACCENT}-{TRG_ACCENT}", exist_ok=True)
        open(translation_dir / f"{SRC_ACCENT}-{TRG_ACCENT}" / f"files.{split}.{SRC_ACCENT}", "w").writelines([src_root] + [f"{l}\n" for l in src_tsv])
        open(translation_dir / f"{SRC_ACCENT}-{TRG_ACCENT}" / f"files.{split}.{TRG_ACCENT}", "w").writelines([tgt_root] + [f"{l}\n" for l in tgt_tsv])
        open(translation_dir / f"{SRC_ACCENT}-{TRG_ACCENT}" / f"{split}.{SRC_ACCENT}", "w").writelines(src_km)
        open(translation_dir / f"{SRC_ACCENT}-{TRG_ACCENT}" / f"{split}.{TRG_ACCENT}", "w").writelines(tgt_km)


    # fairseq-preprocess the translation data
    os.makedirs(translation_dir / "tokenized", exist_ok=True)
    translation_preprocess(translation_dir / f"{SRC_ACCENT}-{TRG_ACCENT}", SRC_ACCENT, TRG_ACCENT, args.dict)#, only_train=SRC_EMOTION==TRG_EMOTION)
    os.system(f"cp -rf {translation_dir}/**/tokenized/* {translation_dir}/tokenized")

if __name__ == "__main__":
    main()