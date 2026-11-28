"""Seed grouping: configs that differ only by calibration seed must land in the same family."""
from src.phase3 import family_of


def test_seeds_group_together_and_activation_type_is_kept():
    fams = {family_of(f"int8_minmax_n512_s8_s{s}_{e}") for s in (0, 1, 2) for e in ("emu",)}
    assert fams == {"int8_minmax_n512_s8_emu"}  # "_s8_" is the activation type, not a seed


def test_exec_modes_stay_separate():
    assert family_of("int8_minmax_n512_s8_s0_emu") != family_of("int8_minmax_n512_s8_s0_real")


def test_reference_and_fp16():
    assert family_of("fp32") is None
    assert family_of("fp16") == "fp16"


def test_per_tensor_dose_name():
    fams = {family_of(f"int8_minmax_n512_s8_pt_s{s}_emu") for s in (0, 1, 2)}
    assert fams == {"int8_minmax_n512_s8_pt_emu"}


def test_weight_bits_dose_name():
    assert family_of("int8_minmax_n512_s8_w4_s1_emu") == "int8_minmax_n512_s8_w4_emu"


def test_nncf_openvino_names():
    fams = {family_of(f"int8_minmax_n512_s8_nncf_s{s}_{e}") for s in (0, 1, 2) for e in ("ov",)}
    assert fams == {"int8_minmax_n512_s8_nncf_ov"}
    assert family_of("int8_minmax_n512_s8_nncf_s0_emu") == "int8_minmax_n512_s8_nncf_emu"


def test_float_output_ablation_name():
    assert family_of("int8_minmax_n512_s8_fout_s2_emu") == "int8_minmax_n512_s8_fout_emu"
