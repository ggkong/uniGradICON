import os
import sys
from pathlib import Path

import itk
import numpy as np
import torch

local_src = os.path.abspath("src")
sys.path.insert(0, local_src)

import icon_registration.itk_wrapper
from unigradicon import get_multigradicon, make_sim, preprocess


def rigid_then_affine_registration(fixed_img, moving_img):
    """
    Performs cascaded registration (Rigid -> Affine) using ITK-Elastix to ensure stability.
    """
    param_obj = itk.ParameterObject.New()

    rigid_map = param_obj.GetDefaultParameterMap("rigid")
    rigid_map["Metric"] = ["AdvancedMattesMutualInformation"]
    rigid_map["AutomaticTransformInitialization"] = ["true"]
    param_obj.AddParameterMap(rigid_map)

    affine_map = param_obj.GetDefaultParameterMap("affine")
    affine_map["Metric"] = ["AdvancedMattesMutualInformation"]
    param_obj.AddParameterMap(affine_map)

    warped_img, _ = itk.elastix_registration_method(
        fixed_img, moving_img, parameter_object=param_obj, log_to_console=False
    )
    return warped_img


def match_geometry(source_img, reference_img, interpolate_mode="linear"):
    """
    Resamples source image to match reference geometry.
    """
    if interpolate_mode == "nearest":
        interpolator = itk.NearestNeighborInterpolateImageFunction.New(source_img)
    else:
        interpolator = itk.LinearInterpolateImageFunction.New(source_img)

    return itk.resample_image_filter(
        source_img,
        use_reference_image=True,
        reference_image=reference_img,
        interpolator=interpolator,
    )


def deformable_registration(
    fixed_img,
    moving_img,
    moving_label=None,
    fixed_mod="mri",
    moving_mod="mri",
    similarity="lncc",
    finetune_steps=None,
    device="cuda",
):
    """
    Performs deformable registration (ICON) and warps image/labels (if provided).
    """
    fixed_prep = preprocess(fixed_img, modality=fixed_mod)
    moving_prep = preprocess(moving_img, modality=moving_mod)

    model = get_multigradicon(make_sim(similarity=similarity)).to(device).eval()

    print("Running ICON registration...")
    phi_AB, _ = icon_registration.itk_wrapper.register_pair(
        model, moving_prep, fixed_prep, finetune_steps=finetune_steps
    )

    warped_img = itk.resample_image_filter(
        moving_img,
        transform=phi_AB,
        interpolator=itk.LinearInterpolateImageFunction.New(moving_img),
        use_reference_image=True,
        reference_image=fixed_img,
    )

    warped_lbl = None
    if moving_label:
        print("Warping labels...")
        warped_lbl = itk.resample_image_filter(
            moving_label,
            transform=phi_AB,
            interpolator=itk.NearestNeighborInterpolateImageFunction.New(moving_label),
            use_reference_image=True,
            reference_image=fixed_img,
        )

    return warped_img, warped_lbl


def postprocess_label(label_img, sigma: float = 1.0):
    """
    Post-processes label image using simple Gaussian smoothing.
    """
    dim = label_img.GetImageDimension()
    LabelImageType = itk.Image[itk.SS, dim]
    FloatImageType = itk.Image[itk.F, dim]

    caster = itk.CastImageFilter[type(label_img), LabelImageType].New()
    caster.SetInput(label_img)
    caster.Update()
    img_ss = caster.GetOutput()

    img_np = itk.GetArrayViewFromImage(img_ss)
    unique_labels = np.unique(img_np)
    unique_labels = unique_labels[unique_labels != 0]

    duplicator = itk.ImageDuplicator[LabelImageType].New()
    duplicator.SetInputImage(img_ss)
    duplicator.Update()
    output_accum = duplicator.GetOutput()
    output_accum.FillBuffer(0)

    for label_val in unique_labels:
        # Binarize specific label
        thresh = itk.BinaryThresholdImageFilter[LabelImageType, LabelImageType].New()
        thresh.SetInput(img_ss)
        thresh.SetLowerThreshold(int(label_val))
        thresh.SetUpperThreshold(int(label_val))
        thresh.SetInsideValue(1)
        thresh.SetOutsideValue(0)

        # Gaussian Smoothing + Thresholding
        to_float = itk.CastImageFilter[LabelImageType, FloatImageType].New()
        to_float.SetInput(thresh.GetOutput())

        gaussian = itk.DiscreteGaussianImageFilter[FloatImageType, FloatImageType].New()
        gaussian.SetInput(to_float.GetOutput())
        gaussian.SetVariance(sigma**2)

        final_thresh = itk.BinaryThresholdImageFilter[
            FloatImageType, LabelImageType
        ].New()
        final_thresh.SetInput(gaussian.GetOutput())
        final_thresh.SetLowerThreshold(0.5)
        final_thresh.SetUpperThreshold(10000.0)
        final_thresh.SetInsideValue(int(label_val))
        final_thresh.SetOutsideValue(0)
        final_thresh.Update()

        # Accumulate
        max_filter = itk.MaximumImageFilter[
            LabelImageType, LabelImageType, LabelImageType
        ].New()
        max_filter.SetInput1(output_accum)
        max_filter.SetInput2(final_thresh.GetOutput())
        max_filter.Update()
        output_accum = max_filter.GetOutput()

    final_caster = itk.CastImageFilter[LabelImageType, type(label_img)].New()
    final_caster.SetInput(output_accum)
    final_caster.Update()

    return final_caster.GetOutput()


def run_pipeline():
    # Template (Fixed for Rigid; Moving for Deformable)
    path_template = (
        "my_codes/data/inputs/mr_eye_mni152/0_tpl-MNI152NLin2009cAsym_res-01_T1w.nii.gz"
    )
    path_template_crop_ref = "my_codes/data/inputs/mr_eye_mni152/1_tpl-MNI152NLin2009cAsym_res-01_T1w_cropped.nii.gz"
    path_template_moving = "my_codes/data/inputs/mr_eye_combined/0_template.nii.gz"
    path_template_label = "my_codes/data/inputs/mr_eye_combined/1_max_prob_map.nii.gz"
    template_mod = "mri"

    # Subjects Directory (Moving for Rigid; Fixed for Deformable)
    subjects_dir = Path("my_codes/data/inputs/tiantan001")
    subject_mod = "mri"

    finetune_steps = 200
    similarity = "lncc2"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Outputs
    out_dir = Path("my_codes/data/outputs/tiantan001")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading template images...")
    template_img = itk.imread(path_template, itk.F)
    template_crop_ref = itk.imread(path_template_crop_ref, itk.F)
    template_moving = itk.imread(path_template_moving, itk.F)
    template_labels = itk.imread(path_template_label, itk.F)

    subject_files = sorted(subjects_dir.glob("*.nii.gz"))
    print(f"Found {len(subject_files)} subjects to process.")

    for subject_path in subject_files:
        subject_id = subject_path.name.replace(".nii.gz", "")
        print(f"\nProcessing subject: {subject_id}")

        out_rigid = out_dir / f"{subject_id}_01_rigid.nii.gz"
        out_rigid_crop = out_dir / f"{subject_id}_02_roi.nii.gz"
        out_final_reg = out_dir / f"{subject_id}_03_warped_template.nii.gz"
        out_final_lbl = out_dir / f"{subject_id}_04_final_label.nii.gz"

        print("  Loading subject image...")
        subject_img = itk.imread(str(subject_path), itk.F)

        print("  Step 1: Rigid Registration...")
        subject_rigid = rigid_then_affine_registration(template_img, subject_img)
        itk.imwrite(subject_rigid, str(out_rigid))

        print("  Step 2: Cropping to ROI...")
        subject_cropped = match_geometry(subject_rigid, template_crop_ref)
        itk.imwrite(subject_cropped, str(out_rigid_crop))

        print("  Step 3: Deformable Registration & Label Propagation...")
        warped_template, warped_label = deformable_registration(
            fixed_img=subject_cropped,
            moving_img=template_moving,
            moving_label=template_labels,
            fixed_mod=subject_mod,
            moving_mod=template_mod,
            finetune_steps=finetune_steps,
            similarity=similarity,
            device=device,
        )

        print("  Filtering and casting labels...")
        # Filter labels: Keep 0 (Background), 2 (Globe), 3 (Optic Nerve), 6-9 (Muscles)
        valid_labels = [0, 2, 3, 6, 7, 8, 9]
        warped_label_np = itk.GetArrayFromImage(warped_label).astype(np.uint8)
        warped_label_np[~np.isin(warped_label_np, valid_labels)] = 0
        filtered_label = itk.GetImageFromArray(warped_label_np)
        filtered_label.CopyInformation(warped_label)

        print("  Post-processing labels...")
        final_label = postprocess_label(filtered_label, sigma=1.0)

        print("  Saving final results...")
        itk.imwrite(warped_template, str(out_final_reg))
        itk.imwrite(final_label, str(out_final_lbl))

    print("\nAll subjects processed.")


if __name__ == "__main__":
    run_pipeline()
