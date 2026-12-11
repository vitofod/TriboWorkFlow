# Author: Vito Foderà
# Created: 2026-12-11
#
# Adapted from examples/dispersion/utils.py of nvalchemi-toolkit-ops
# (https://github.com/NVIDIA/nvalchemi-toolkit-ops, the same file at the tags v0.4.1 and v0.6.0):
#
#   SPDX-FileCopyrightText: Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES.
#   All rights reserved.
#   SPDX-License-Identifier: Apache-2.0
#
#   Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file
#   except in compliance with the License. You may obtain a copy of the License at
#   http://www.apache.org/licenses/LICENSE-2.0. Unless required by applicable law or agreed to
#   in writing, software distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for
#   the specific language governing permissions and limitations under the License.
#
# Changes: only the functions that build the tables are kept (_download_and_extract_tgz,
# _find_fortran_array, _parse_pars_array, _limit, _build_arrays, extract_dftd3_parameters),
# their code unchanged except that the archive is downloaded with urllib of the standard
# library instead of requests; the file is written where the command line says, not in
# ~/.cache/nvalchemiops, and its SHA-256 is printed.

"""Make the file of the reference tables of DFT-D3 for the D3 of TorchSim.

The D3 model of TorchSim (``torch_sim.models.dispersion.D3DispersionModel``) needs the
reference tables of DFT-D3 (covalent radii, <r⁴>/<r²>, the C6 coefficients and their
coordination numbers, elements 1-94, atomic units), which neither TorchSim nor its kernel
(nvalchemi-toolkit-ops) ships. This script builds them once from the Fortran code of DFT-D3 of
the Grimme group, downloaded from the site of the group (MD5 of the archive checked) or read
from a local copy, and saves them with ``torch.save`` as a dictionary of tensors (``rcov``,
``r4r2``, ``c6ab``, ``cn_ref``). The executor of batches (``torchsim_run.py``) reads the file
named by ``[mlip.dispersion] parameters``.

A script of the Python environment of the MLIP (it needs ``torch`` and ``numpy``), run once on
a machine that can reach the internet, e.g. the login node of the cluster::

    <python of the MLIP> -I d3_tables.py /path/to/dftd3_parameters.pt
    <python of the MLIP> -I d3_tables.py /path/to/dftd3_parameters.pt --from-dir /path/to/dftd3

``--from-dir`` reads ``dftd3.f`` and ``pars.f`` from a directory instead of downloading them.
The SHA-256 printed at the end is the one that ``observed`` of every calculation records as
``dispersion_sha256``.

To remove: not verified that the array ``r2r4`` of the Fortran code is the quantity that the
kernel reads as ``r4r2`` (the copy is direct, as in the example of NVIDIA).
"""

import argparse
import hashlib
import io
import re
import sys
import tarfile
import urllib.request
from hashlib import md5
from pathlib import Path

import numpy as np
import torch

# URL for DFT-D3 parameter files from Grimme group
DFTD3_TGZ_URL = "https://www.chemie.uni-bonn.de/grimme/de/software/dft-d3/dftd3.tgz"
REFERENCE_MD5 = "a76c752e587422c239c99109547516d2"


def _download_and_extract_tgz(url: str) -> dict[str, str]:
    """
    Download and extract Fortran source files from .tgz archive.

    Parameters
    ----------
    url : str
        URL to .tgz archive

    Returns
    -------
    dict[str, str]
        Dictionary mapping filenames to their contents.
        Keys are base filenames (e.g., "dftd3.f", "pars.f")

    Raises
    ------
    urllib.error.URLError
        If download fails
    tarfile.TarError
        If extraction fails
    ValueError
        If MD5 checksum verification fails
    """
    with urllib.request.urlopen(url, timeout=30) as response:
        content_bytes = response.read()

    # Verify MD5 checksum
    hasher = md5(usedforsecurity=False)
    hasher.update(content_bytes)
    computed_md5 = hasher.hexdigest()
    if computed_md5 != REFERENCE_MD5:
        raise ValueError(
            f"MD5 checksum verification failed for downloaded archive.\n"
            f"Expected: {REFERENCE_MD5}\n"
            f"Got:      {computed_md5}\n"
            "The archive may have been modified or corrupted. "
            "Please verify the source or provide a local dftd3_ref directory path."
        )

    # Extract files from tar.gz archive
    extracted_files = {}
    with tarfile.open(fileobj=io.BytesIO(content_bytes), mode="r:gz") as tar:  # NOSONAR
        for member in tar.getmembers():
            if member.isfile() and member.name.endswith((".f", ".F")):
                # Extract file content
                file_obj = tar.extractfile(member)
                if file_obj is not None:
                    content = file_obj.read().decode("utf-8", errors="ignore")
                    # Store with base filename as key
                    basename = Path(member.name).name
                    extracted_files[basename] = content

    return extracted_files


def _find_fortran_array(content: str, var_name: str) -> np.ndarray:
    """
    Parse Fortran data array by variable name, skipping comments.

    Parameters
    ----------
    content : str
        Fortran source file content
    var_name : str
        Variable name to search for

    Returns
    -------
    np.ndarray
        Parsed array values as float64

    Raises
    ------
    ValueError
        If variable not found or parsing fails
    """
    lines = content.splitlines()

    in_data_block = False
    data_lines = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("!") or stripped.lower().startswith("c "):
            continue

        if not in_data_block:
            if re.match(rf"^\s*data\s+{var_name}\s*/\s*", line, re.IGNORECASE):
                in_data_block = True
                data_lines.append(line)
        else:
            data_lines.append(line)
            if "/" in line and not line.strip().startswith("!"):
                break

    if not data_lines:
        raise ValueError(f"Variable '{var_name}' not found in Fortran source")

    data_str = " ".join(data_lines)
    pattern = rf"data\s+{var_name}\s*/\s*(.*?)\s*/"
    match = re.search(pattern, data_str, re.DOTALL | re.IGNORECASE)

    if not match:
        raise ValueError(f"Failed to parse '{var_name}'")

    content = match.group(1)
    lines_clean = []
    for line in content.split("\n"):
        if "!" in line:
            line = line[: line.index("!")]
        lines_clean.append(line)
    content = " ".join(lines_clean)

    numbers = re.findall(r"[-+]?\d+\.\d+(?:_wp)?", content)  # NOSONAR
    values = [float(n.replace("_wp", "")) for n in numbers]

    return np.array(values, dtype=np.float64)


def _parse_pars_array(content: str) -> np.ndarray:
    """
    Parse pars array containing [C6, Z_i, Z_j, CN_i, CN_j] records.

    Parameters
    ----------
    content : str
        Fortran pars.f file content

    Returns
    -------
    np.ndarray
        Array of shape [n_records, 5] containing parameter records

    Notes
    -----
    Each record contains:
    - C6 coefficient value
    - Encoded atomic number for element i
    - Encoded atomic number for element j
    - Coordination number for element i
    - Coordination number for element j
    """
    values = []
    in_data_section = False

    for line in content.splitlines():
        if "real*8" in line.lower() and "pars" in line.lower():
            continue

        if "pars(" in line.lower() and "=(" in line:
            in_data_section = True

        if not in_data_section:
            continue

        if "/)" in line:
            in_data_section = False

        if "!" in line:
            line = line[: line.index("!")]

        line = line.replace("pars(", " ").replace("=(/", " ")
        line = line.replace("/)", " ").replace(":", " ")

        numbers = re.findall(r"[-+]?\d+\.\d+[eEdD][-+]?\d+", line)  # NOSONAR
        values.extend(
            float(num_str.replace("D", "e").replace("d", "e")) for num_str in numbers
        )

    values = np.array(values, dtype=np.float64)
    n_records = len(values) // 5

    if len(values) % 5 != 0:
        values = values[: n_records * 5]

    return values.reshape(n_records, 5)


def _limit(encoded: int) -> tuple[int, int]:
    """
    Decode Fortran element encoding.

    The Fortran implementation encodes atomic number and coordination number
    index into a single integer.

    Parameters
    ----------
    encoded : int
        Encoded value from Fortran (atomic_number + 100 * (cn_index - 1))

    Returns
    -------
    atom : int
        Atomic number (1-94)
    cn_idx : int
        Coordination number index (1-5)

    Examples
    --------
    >>> _limit(101)
    (1, 2)
    >>> _limit(201)
    (1, 3)
    """
    atom = encoded
    cn_idx = 1

    while atom > 100:
        atom -= 100
        cn_idx += 1

    return atom, cn_idx


def _build_arrays(pars_records: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Build c6ab and cn_ref arrays from pars records.

    Parameters
    ----------
    pars_records : np.ndarray
        Array of shape [n_records, 5] from _parse_pars_array

    Returns
    -------
    c6ab : np.ndarray
        C6 coefficients array [95, 95, 5, 5] as float32
    cn_ref : np.ndarray
        Coordination number reference grid [95, 95, 5, 5] as float32

    Notes
    -----
    Arrays are indexed from 0 but element 0 is unused (reserved for padding).
    Valid atomic numbers are 1-94.
    """
    c6ab = np.zeros((95, 95, 5, 5), dtype=np.float32)
    cn_ref = np.full((95, 95, 5, 5), -1.0, dtype=np.float32)
    cn_values = {elem: {} for elem in range(95)}

    for record in pars_records:
        c6_val, z_i_enc, z_j_enc, cn_i, cn_j = record

        iat, iadr = _limit(int(z_i_enc))
        jat, jadr = _limit(int(z_j_enc))

        if iat < 1 or iat > 94 or jat < 1 or jat > 94:
            continue
        if iadr < 1 or iadr > 5 or jadr < 1 or jadr > 5:
            continue

        iadr_py = iadr - 1
        jadr_py = jadr - 1

        c6ab[iat, jat, iadr_py, jadr_py] = c6_val
        c6ab[jat, iat, jadr_py, iadr_py] = c6_val

        if iadr_py not in cn_values[iat]:
            cn_values[iat][iadr_py] = cn_i
        if jadr_py not in cn_values[jat]:
            cn_values[jat][jadr_py] = cn_j

    for elem in range(1, 95):
        for partner in range(1, 95):
            for cn_idx in range(5):
                if cn_idx in cn_values[elem]:
                    cn_ref[elem, partner, cn_idx, :] = cn_values[elem][cn_idx]

    return c6ab, cn_ref


def extract_dftd3_parameters(
    dftd3_ref_dir: Path | None = None,
) -> dict[str, torch.Tensor]:
    """
    Extract DFT-D3 parameters from the reference data.

    This function either reads local Fortran source files or downloads them from
    the Grimme group website, then extracts the DFT-D3 parameters needed for
    dispersion corrections. The parameters are then converted to a dictionary
    of PyTorch tensors in the expected format for the ``nvalchemiops`` DFT-D3 kernels.

    Parameters
    ----------
    dftd3_ref_dir : Path or None, optional
        Path to directory containing dftd3.f and pars.f from the reference
        implementation. If None, the reference data is pulled from the
        Grimme group page.

    Returns
    -------
    dict[str, torch.Tensor]
        Dictionary containing parameter tensors:
        - "rcov": Covalent radii [95] in Bohr (float32)
        - "r4r2": <r⁴>/<r²> expectation values [95] (float32)
        - "c6ab": C6 reference values [95, 95, 5, 5] (float32)
        - "cn_ref": CN reference grid [95, 95, 5, 5] (float32)

    Raises
    ------
    FileNotFoundError
        If dftd3_ref_dir is provided but files don't exist
    RuntimeError
        If the download or the extraction fails (when dftd3_ref_dir is None)
    ValueError
        If parsing fails

    Notes
    -----
    All parameters are in atomic units (Bohr for distances).
    Index 0 is reserved for padding; valid atomic numbers are 1-94.
    """
    if dftd3_ref_dir is not None:
        # Use local files
        if not dftd3_ref_dir.exists():
            raise FileNotFoundError(f"Directory not found: {dftd3_ref_dir}")

        dftd3_f = dftd3_ref_dir / "dftd3.f"  # NOSONAR
        pars_f = dftd3_ref_dir / "pars.f"  # NOSONAR

        if not dftd3_f.exists():
            raise FileNotFoundError(f"File not found: {dftd3_f}")
        if not pars_f.exists():
            raise FileNotFoundError(f"File not found: {pars_f}")

        print(f"Reading DFT-D3 parameter files from: {dftd3_ref_dir}")
        with open(dftd3_f) as f:
            dftd3_content = f.read()
        with open(pars_f) as f:
            pars_content = f.read()
        print("  Files loaded")
    else:
        # Download from web
        print("Downloading DFT-D3 parameter files from Grimme group website...")
        try:
            print(f"  Downloading archive from {DFTD3_TGZ_URL}")
            extracted_files = _download_and_extract_tgz(DFTD3_TGZ_URL)
            print("  Download and extraction complete")

            # Extract the required files
            if "dftd3.f" not in extracted_files:
                raise ValueError("dftd3.f not found in archive")
            if "pars.f" not in extracted_files:
                raise ValueError("pars.f not found in archive")

            dftd3_content = extracted_files["dftd3.f"]
            pars_content = extracted_files["pars.f"]

        except OSError as e:  # urllib.error.URLError and timeouts
            raise RuntimeError(
                f"Failed to download DFT-D3 parameter files: {e}\n"
                "Please check your internet connection and try again, or provide "
                "a local dftd3_ref directory path."
            ) from e
        except (tarfile.TarError, ValueError) as e:
            raise RuntimeError(
                f"Failed to extract DFT-D3 parameter files from archive: {e}\n"
                "The archive format may have changed. Please provide "
                "a local dftd3_ref directory path."
            ) from e

    # Parse Fortran arrays
    print("Parsing Fortran source files...")
    r2r4_94 = _find_fortran_array(dftd3_content, "r2r4")
    rcov_94 = _find_fortran_array(dftd3_content, "rcov")
    pars_records = _parse_pars_array(pars_content)

    # Build parameter arrays (index 0 reserved, elements 1-94)
    r4r2 = np.zeros(95, dtype=np.float32)
    r4r2[1:95] = r2r4_94.astype(np.float32)

    rcov = np.zeros(95, dtype=np.float32)
    rcov[1:95] = rcov_94.astype(np.float32)

    c6ab, cn_ref = _build_arrays(pars_records)
    print("  Parsing complete")

    # Convert to PyTorch tensors
    return {
        "rcov": torch.from_numpy(rcov),
        "r4r2": torch.from_numpy(r4r2),
        "c6ab": torch.from_numpy(c6ab),
        "cn_ref": torch.from_numpy(cn_ref),
    }


def main(argv=None):
    """Command line: ``d3_tables.py OUTPUT [--from-dir DIR]``. Returns the exit code."""
    parser = argparse.ArgumentParser(description='Make the file of the reference tables of '
                                     'DFT-D3 for the D3 of TorchSim.')
    parser.add_argument('output', type=Path, help='file to write, e.g. dftd3_parameters.pt; '
                        'never overwritten')
    parser.add_argument('--from-dir', type=Path, default=None,
                        help='directory with dftd3.f and pars.f, instead of the download')
    args = parser.parse_args(argv)
    if args.output.exists():
        # The SHA-256 of the file is recorded by every calculation that uses it.
        print(f'{args.output} exists: give another path', file=sys.stderr)
        return 1
    parameters = extract_dftd3_parameters(args.from_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(parameters, args.output)
    print(f'written: {args.output.resolve()}')
    for name, tensor in parameters.items():
        print(f'  {name}: {tuple(tensor.shape)} {tensor.dtype}')
    print(f'sha256: {hashlib.sha256(args.output.read_bytes()).hexdigest()}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
