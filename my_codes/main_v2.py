
import os
import sys
import argparse
import multiprocessing
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import itk

# --- 1. 动态添加 src 目录到 Python 路径 ---
current_script_path = Path(__file__).resolve()
# 假设目录结构是: project_root/my_codes/main_v2.py
project_root = current_script_path.parent.parent
local_src = project_root / "src"

if str(local_src) not in sys.path:
    print(f"Adding source path: {local_src}")
    sys.path.insert(0, str(local_src))

import icon_registration.itk_wrapper
from unigradicon import get_multigradicon, make_sim, preprocess


# --- 2. 核心配准函数定义 (Core Functions) ---

def rigid_then_affine_registration(fixed_img, moving_img):
    """
    使用 ITK-Elastix 执行级联配准 (先刚性后仿射) 以确保稳定性。
    """
    param_obj = itk.ParameterObject.New()

    # 1. 刚性配准步骤 (Rigid Step)
    rigid_map = param_obj.GetDefaultParameterMap("rigid")
    rigid_map["Metric"] = ["AdvancedMattesMutualInformation"]
    rigid_map["AutomaticTransformInitialization"] = ["true"]
    param_obj.AddParameterMap(rigid_map)

    # 2. 仿射配准步骤 (Affine Step)
    affine_map = param_obj.GetDefaultParameterMap("affine")
    affine_map["Metric"] = ["AdvancedMattesMutualInformation"]
    param_obj.AddParameterMap(affine_map)

    # 执行配准
    warped_img, _ = itk.elastix_registration_method(
        fixed_img, moving_img, parameter_object=param_obj, log_to_console=False
    )
    return warped_img


def match_geometry(source_img, reference_img, interpolate_mode="linear"):
    """
    重采样源图像以匹配参考图像的几何属性 (用于裁剪)。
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
    执行非刚性/可变形配准 (uniGradICON)。
    """
    # 预处理图像
    fixed_prep = preprocess(fixed_img, modality=fixed_mod)
    moving_prep = preprocess(moving_img, modality=moving_mod)

    # 加载预训练模型 (每个进程独立加载)
    model = get_multigradicon(make_sim(similarity=similarity)).to(device).eval()

    # 计算变换场 phi_AB
    phi_AB, _ = icon_registration.itk_wrapper.register_pair(
        model, moving_prep, fixed_prep, finetune_steps=finetune_steps
    )

    # 变换图像
    warped_img = itk.resample_image_filter(
        moving_img,
        transform=phi_AB,
        interpolator=itk.LinearInterpolateImageFunction.New(moving_img),
        use_reference_image=True,
        reference_image=fixed_img,
    )

    warped_lbl = None
    if moving_label:
        # 变换标签 (最近邻插值)
        warped_lbl = itk.resample_image_filter(
            moving_label,
            transform=phi_AB,
            interpolator=itk.NearestNeighborInterpolateImageFunction.New(moving_label),
            use_reference_image=True,
            reference_image=fixed_img,
        )

    return warped_img, warped_lbl


def process_single_subject(args):
    """
    单个受试者的处理函数 (Worker Function)。
    包含了完整的处理流水线: Rigid -> Crop -> Deformable -> Post-process
    """
    subject_path, out_dir, template_paths, config = args
    
    subject_id = subject_path.name.replace(".nii.gz", "")
    print(f"[{subject_id}] Starting processing... (开始处理)")
    
    start_time = time.time()

    # 解包配置
    finetune_steps = config['finetune_steps']
    similarity = config['similarity']
    device = config['device']
    subject_mod = config['subject_mod']
    template_mod = config['template_mod']

    # 解包路径
    path_template = template_paths['template']
    path_crop_ref = template_paths['crop_ref']
    path_moving = template_paths['moving']
    path_label = template_paths['label']

    # 定义输出路径
    out_rigid = out_dir / f"{subject_id}_01_rigid.nii.gz"
    out_rigid_crop = out_dir / f"{subject_id}_02_roi.nii.gz"
    out_final_reg = out_dir / f"{subject_id}_03_warped_template.nii.gz"
    out_final_lbl = out_dir / f"{subject_id}_04_final_label.nii.gz"

    try:
        # --- 加载模板数据 (每个进程独立加载，避免跨进程共享大对象) ---
        template_img = itk.imread(str(path_template), itk.F)
        
        if path_crop_ref and path_crop_ref.exists():
            template_crop_ref = itk.imread(str(path_crop_ref), itk.F)
        else:
            return f"[{subject_id}] Failed: Crop ref missing"

        if path_moving and path_moving.exists():
            template_moving = itk.imread(str(path_moving), itk.F)
        else:
            return f"[{subject_id}] Failed: Moving template missing"

        if path_label and path_label.exists():
            template_labels = itk.imread(str(path_label), itk.F)
        else:
            return f"[{subject_id}] Failed: Template labels missing"

        # --- 加载受试者数据 ---
        subject_img = itk.imread(str(subject_path), itk.F)

        # --- Step 1: Rigid Registration ---
        subject_rigid = rigid_then_affine_registration(template_img, subject_img)
        itk.imwrite(subject_rigid, str(out_rigid))

        # --- Step 2: Cropping to ROI ---
        subject_cropped = match_geometry(subject_rigid, template_crop_ref)
        itk.imwrite(subject_cropped, str(out_rigid_crop))

        # --- Step 3: Deformable Registration ---
        step3_start = time.time()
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
        step3_duration = time.time() - step3_start

        # --- Step 4: Filtering & Saving ---
        # 仅保留有效标签: 0(背景), 2(眼球), 3(视神经), 6-9(肌肉)
        valid_labels = [0, 2, 3, 6, 7, 8, 9]
        warped_label_np = itk.GetArrayFromImage(warped_label).astype(np.uint8)
        warped_label_np[~np.isin(warped_label_np, valid_labels)] = 0
        filtered_label = itk.GetImageFromArray(warped_label_np)
        filtered_label.CopyInformation(warped_label)

        itk.imwrite(warped_template, str(out_final_reg))
        itk.imwrite(filtered_label, str(out_final_lbl))
        
        elapsed = time.time() - start_time
        return f"[{subject_id}] Completed in {elapsed:.2f}s (Step 3: {step3_duration:.2f}s)"

    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"[{subject_id}] Error: {str(e)}"


# --- 3. 主执行流程 (Main Execution Flow) ---

def run_pipeline():
    parser = argparse.ArgumentParser(description="UniGradICON Parallel Batch Processing (Main V2)")
    parser.add_argument("--workers", type=int, default=2, help="Number of parallel workers (default: 2)")
    parser.add_argument("--steps", type=int, default=50, help="Finetune steps for registration (default: 50)")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use (cuda/cpu)")
    
    # 允许在 notebook 或其他环境中调用时不传参而不报错
    args, unknown = parser.parse_known_args()

    # --- 定义路径 ---
    current_dir = Path(__file__).parent.resolve()
    data_root = current_dir / "data"

    path_template = data_root / "inputs/mr_eye_mni152/0_tpl-MNI152NLin2009cAsym_res-01_T1w.nii.gz"
    path_template_crop_ref = data_root / "inputs/mr_eye_mni152/1_tpl-MNI152NLin2009cAsym_res-01_T1w_cropped.nii.gz"
    path_template_moving = data_root / "inputs/mr_eye_combined/0_template.nii.gz"
    path_template_label = data_root / "inputs/mr_eye_combined/1_max_prob_map.nii.gz"
    
    subjects_dir = data_root / "inputs/ixi-t2"
    out_dir = data_root / "outputs/ixi-t2-batch-parallel"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # --- 检查关键文件 ---
    if not path_template.exists():
        print(f"Error: Template file not found: {path_template}")
        return
    if not subjects_dir.exists():
        print(f"Error: Subjects directory not found: {subjects_dir}")
        return

    # --- 打包参数 ---
    template_paths = {
        'template': path_template,
        'crop_ref': path_template_crop_ref,
        'moving': path_template_moving,
        'label': path_template_label
    }
    
    config = {
        'finetune_steps': args.steps,
        'similarity': "lncc2",
        'device': args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu',
        'subject_mod': "mri",
        'template_mod': "mri"
    }

    # --- 获取受试者列表 ---
    subject_files = sorted(list(subjects_dir.glob("*.nii.gz")))
    print(f"Found {len(subject_files)} subjects.")
    print(f"Configuration: Workers={args.workers}, Device={config['device']}, Steps={config['finetune_steps']}")

    # --- 准备任务列表 ---
    tasks = []
    for subject_path in subject_files:
        tasks.append((subject_path, out_dir, template_paths, config))

    # --- 并行执行 ---
    total_start = time.time()
    
    if args.workers > 1:
        print(f"Starting parallel processing with {args.workers} workers...")
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for result in executor.map(process_single_subject, tasks):
                print(result)
    else:
        print("Starting sequential processing...")
        for task in tasks:
            print(process_single_subject(task))

    total_end = time.time()
    print(f"\nAll subjects processed. Total time: {total_end - total_start:.2f}s")


if __name__ == "__main__":
    # Windows 下多进程必须在 if __name__ == "__main__": 保护下运行
    try:
        multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError:
        pass
    run_pipeline()
