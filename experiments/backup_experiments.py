#!/usr/bin/env python3
"""
实验结果备份和恢复工具
确保实验结果不会丢失
"""
import shutil
import json
import argparse
from pathlib import Path
from datetime import datetime
import tarfile


def backup_results(backup_dir="backups", compress=True):
    """备份所有实验结果"""
    backup_dir = Path(backup_dir)
    backup_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_name = f"experiments_backup_{timestamp}"

    results_dir = Path("results/run")
    configs_dir = Path("configs/ablation_snr")

    if not results_dir.exists():
        print("❌ 没有找到实验结果目录")
        return None

    # 创建备份
    if compress:
        backup_file = backup_dir / f"{backup_name}.tar.gz"
        print(f"正在创建压缩备份: {backup_file}")

        with tarfile.open(backup_file, "w:gz") as tar:
            # 备份结果
            for exp_dir in results_dir.iterdir():
                if exp_dir.is_dir():
                    tar.add(exp_dir, arcname=f"results/run/{exp_dir.name}")

            # 备份配置
            if configs_dir.exists():
                tar.add(configs_dir, arcname="configs/ablation_snr")

            # 备份日志
            if Path("ablation_snr_comparison.log").exists():
                tar.add("ablation_snr_comparison.log")

        print(f"✓ 备份完成: {backup_file}")
        print(f"  大小: {backup_file.stat().st_size / 1024 / 1024:.2f} MB")
        return backup_file
    else:
        backup_path = backup_dir / backup_name
        backup_path.mkdir(parents=True, exist_ok=True)

        # 复制结果
        if results_dir.exists():
            shutil.copytree(results_dir, backup_path / "results" / "run", dirs_exist_ok=True)

        # 复制配置
        if configs_dir.exists():
            shutil.copytree(configs_dir, backup_path / "configs" / "ablation_snr", dirs_exist_ok=True)

        print(f"✓ 备份完成: {backup_path}")
        return backup_path


def list_backups(backup_dir="backups"):
    """列出所有备份"""
    backup_dir = Path(backup_dir)

    if not backup_dir.exists():
        print("没有找到备份目录")
        return []

    backups = []
    for item in backup_dir.iterdir():
        if item.is_file() and item.suffix == ".gz":
            backups.append({
                "name": item.name,
                "path": item,
                "size": item.stat().st_size / 1024 / 1024,
                "time": datetime.fromtimestamp(item.stat().st_mtime)
            })
        elif item.is_dir() and item.name.startswith("experiments_backup_"):
            backups.append({
                "name": item.name,
                "path": item,
                "size": sum(f.stat().st_size for f in item.rglob("*") if f.is_file()) / 1024 / 1024,
                "time": datetime.fromtimestamp(item.stat().st_mtime)
            })

    backups.sort(key=lambda x: x["time"], reverse=True)

    print(f"\n{'='*80}")
    print("可用备份:")
    print(f"{'='*80}")
    for i, backup in enumerate(backups, 1):
        print(f"{i}. {backup['name']}")
        print(f"   时间: {backup['time'].strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"   大小: {backup['size']:.2f} MB")
        print()

    return backups


def restore_backup(backup_path, target_dir="."):
    """恢复备份"""
    backup_path = Path(backup_path)
    target_dir = Path(target_dir)

    if not backup_path.exists():
        print(f"❌ 备份不存在: {backup_path}")
        return False

    print(f"正在恢复备份: {backup_path}")

    if backup_path.is_file() and backup_path.suffix == ".gz":
        # 解压缩备份
        with tarfile.open(backup_path, "r:gz") as tar:
            tar.extractall(target_dir)
    else:
        # 复制目录
        if (backup_path / "results").exists():
            shutil.copytree(backup_path / "results", target_dir / "results", dirs_exist_ok=True)
        if (backup_path / "configs").exists():
            shutil.copytree(backup_path / "configs", target_dir / "configs", dirs_exist_ok=True)

    print(f"✓ 恢复完成")
    return True


def export_summary(output_file="experiment_summary.json"):
    """导出实验摘要（轻量级，便于快速查看）"""
    results_dir = Path("results/run")
    summary = {
        "export_time": datetime.now().isoformat(),
        "experiments": []
    }

    for exp_dir in results_dir.iterdir():
        if not exp_dir.is_dir():
            continue

        exp_info = {
            "name": exp_dir.name,
            "status": "unknown"
        }

        summary_file = exp_dir / "summary.json"
        if summary_file.exists():
            with open(summary_file, 'r') as f:
                exp_summary = json.load(f)
                exp_info.update({
                    "status": "completed",
                    "best_val_acc": exp_summary.get("best_val_acc", 0),
                    "best_epoch": exp_summary.get("best_epoch", 0),
                    "total_epochs": exp_summary.get("total_epochs", 0),
                    "total_params": exp_summary.get("total_params", 0)
                })
        else:
            history_file = exp_dir / "history.csv"
            if history_file.exists():
                exp_info["status"] = "running"

        summary["experiments"].append(exp_info)

    with open(output_file, 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"✓ 实验摘要已导出: {output_file}")
    return output_file


def main():
    parser = argparse.ArgumentParser(description="实验结果备份和恢复工具")
    parser.add_argument("action", choices=["backup", "list", "restore", "export"],
                       help="操作: backup(备份), list(列出), restore(恢复), export(导出摘要)")
    parser.add_argument("--backup_dir", type=str, default="backups",
                       help="备份目录")
    parser.add_argument("--backup_path", type=str,
                       help="要恢复的备份路径")
    parser.add_argument("--no_compress", action="store_true",
                       help="不压缩备份")
    args = parser.parse_args()

    if args.action == "backup":
        backup_results(args.backup_dir, compress=not args.no_compress)
        export_summary()

    elif args.action == "list":
        list_backups(args.backup_dir)

    elif args.action == "restore":
        if not args.backup_path:
            print("❌ 请指定备份路径: --backup_path <path>")
            return
        restore_backup(args.backup_path)

    elif args.action == "export":
        export_summary()


if __name__ == "__main__":
    main()
