"""Scan a data folder and convert supported signal files to NPZ.

This script walks the provided data folder and converts WAV, CSV and
EDF files into the standardized BioSignal NPZ format using the
converters in the 'converters' package.
"""

import sys
from pathlib import Path
import json

# Must run before the project imports below, otherwise it has no effect.
sys.path.insert(0, str(Path(__file__).parent))

# pylint: disable=wrong-import-position
from converters.wav_converter import convert_wav
from converters.csv_converter import convert_csv
from converters.edf_converter import convert_edf

KNOWN_PLANT_GENERA = (
    "Araucaria", "Capsicum", "Cyperus", "Daucus", "Dionaea", "Drosera",
    "Hedera", "Impatiens", "Liquidambar", "Melissa", "Mentha", "Mimosa",
    "Ocimum", "Origanum", "Peperomia", "Plectranthus", "Polypodiopsida",
    "Rosa", "Ruta", "Salvia", "Solanum", "Trifolium",
)


def detect_organism_from_path(file_path):
    """
    Detect organism type from file path.
    
    Returns: (organism, species, recording_type, source)
    """
    path_obj = Path(file_path)
    path_str = str(file_path).lower()

    # Defaults
    organism = "unknown"
    species = "unknown"
    recording_type = "unknown"
    source = "unknown"

    if any(x in path_str for x in ['plant', 'drosera', 'mimosa', 'tomato', 'araucaria']):
        organism = "plant"
        source = "Plant_Recording"
        recording_type = "plant_type_recording"

        # Determine plant species / genus:
        # Prefer the folder directly under 'plants' or 'plant'
        parts = path_obj.parts
        lower_parts = [p.lower() for p in parts]
        found_species = None
        for tag in ('plants', 'plant'):
            if tag in lower_parts:
                idx = lower_parts.index(tag)
                if idx + 1 < len(parts) - 1:
                    found_species = parts[idx + 1]
                    break
        if not found_species:
            for genus in KNOWN_PLANT_GENERA:
                if genus.lower() in path_str:
                    found_species = genus
                    break
        species = found_species or path_obj.parent.name or "unknown"

    elif any(x in path_str for x in ['shroom', 'fungi', 'mycelium', 'pleurotus', 'oyster']):
        organism = "fungi"
        source = "Fungal_Recording"

        if 'pleurotus' in path_str or 'oyster' in path_str:
            species = "Pleurotus ostreatus"
        else:
            species = "unknown_species"
        recording_type = "mycelium_recording"

    elif any(x in path_str for x in ['human', 'eeg', 'ecg', 'patient', 'baby']):
        organism = "human"
        source = "EEG_Recording"

        if 'baby' in path_str:
            species = "Homo sapiens (infant)"
            recording_type = "EEG"
        else:
            species = "Homo sapiens"
            recording_type = "EEG"

    return organism, species, recording_type, source


def unique_output_file(output_path, stem, used_names):
    """Return a .npz path for 'stem' that was not used earlier in this run.

    Different sub-folders can contain files with the same name
    (e.g. two 'BYB_Recording_2022-11-03_19_23_25.wav'). Without this the
    second conversion silently overwrites the first one.
    """
    name = f"{stem}.npz"
    counter = 1
    while name.lower() in used_names:
        name = f"{stem}__{counter}.npz"
        counter += 1
    used_names.add(name.lower())
    return output_path / name


def _print_and_save_report(output_path, stats, files_processed, errors):
    """Print conversion summary and write conversion_report.json."""
    print("\n" + "=" * 60)
    print("CONVERSION SUMMARY - Standardized BioSignal Format")
    print("=" * 60)

    total_found = sum(s['found'] for s in stats.values())
    total_success = sum(s['success'] for s in stats.values())
    total_failed = sum(s['failed'] for s in stats.values())

    for format_type, counts in stats.items():
        if counts['found'] > 0:
            print(f"{format_type.upper()}: {counts['found']} found -> "
                  f"{counts['success']} OK, {counts['failed']} FAILED")

    print("-" * 60)
    print(f"Total: {total_found} files -> {total_success} converted, {total_failed} errors")
    print(f"Output folder: {output_path.absolute()}")

    organism_counts = {}
    for entry in files_processed:
        org = entry.get('organism', 'unknown')
        organism_counts[org] = organism_counts.get(org, 0) + 1

    print("\nBioSignals by organism:")
    for org, count in sorted(organism_counts.items()):
        print(f"  {org}: {count}")

    if errors:
        print("\nERRORS:")
        for error in errors[:5]:
            print(f"  - {error}")
        if len(errors) > 5:
            print(f"  ... and {len(errors) - 5} more")

    report = {
        'total_found': total_found,
        'total_success': total_success,
        'total_failed': total_failed,
        'stats': stats,
        'files_processed': files_processed,
        'errors': errors,
        'organism_distribution': organism_counts
    }
    report_path = output_path / 'conversion_report.json'
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to: {report_path}")


def process_data_folder(data_folder='data', output_folder='data_converted'):
    """
    Scan data folder and convert all biomedical signals to standardized NPZ format.
    """
    output_path = Path(output_folder)
    output_path.mkdir(exist_ok=True)
    data_path = Path(data_folder)

    if not data_path.exists():
        print(f"[ERROR] Data folder '{data_folder}' not found!")
        return

    converters = {
        '.wav': ('wav', convert_wav, {}),
        '.csv': ('csv', convert_csv, {'fs': None}),
        '.edf': ('edf', convert_edf, {'units': 'µV'}),
    }
    stats = {
        'wav': {'found': 0, 'success': 0, 'failed': 0},
        'csv': {'found': 0, 'success': 0, 'failed': 0},
        'edf': {'found': 0, 'success': 0, 'failed': 0},
    }
    files_processed, errors, used_names = [], [], set()

    for file_path in data_path.rglob('*'):
        if not file_path.is_file():
            continue
        suffix = file_path.suffix.lower()
        if suffix not in converters:
            continue

        fmt_key, converter_fn, extra_kwargs = converters[suffix]
        relative_path = file_path.relative_to(data_path)
        output_file = unique_output_file(output_path, file_path.stem, used_names)
        organism, species, recording_type, source = detect_organism_from_path(file_path)

        stats[fmt_key]['found'] += 1
        print(f"Converting {fmt_key.upper()}: {relative_path}...", end=' ')
        try:
            kwargs = {
                'organism': organism,
                'species': species,
                'recording_type': recording_type,
                'source': source,
                'units': 'unknown',
                **extra_kwargs,
            }
            bio_signal = converter_fn(str(file_path), **kwargs)
            bio_signal.save(str(output_file))
            stats[fmt_key]['success'] += 1
            files_processed.append({
                'type': fmt_key.upper(),
                'organism': organism,
                'species': species,
                'source': str(relative_path),
                'output': output_file.name,
            })
            print("[OK]")
        except (OSError, ValueError, RuntimeError, ImportError) as e:
            error_msg = f"Error processing {relative_path}: {e}"
            print(f"[FAILED] {error_msg}")
            errors.append(error_msg)
            stats[fmt_key]['failed'] += 1

    _print_and_save_report(output_path, stats, files_processed, errors)


if __name__ == '__main__':
    if len(sys.argv) > 1:
        data_folder_system = sys.argv[1]
        output_folder_system = sys.argv[2] if len(sys.argv) > 2 else 'data_converted'
        process_data_folder(data_folder_system, output_folder_system)
    else:
        process_data_folder()
