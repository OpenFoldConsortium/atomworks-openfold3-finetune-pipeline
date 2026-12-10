# Ligand-input fixtures: provenance

**Source.** OpenADMET PXR challenge structure data package (Fraser Lab, UCSF; structures
unblinded 2026-07-03,
https://openadmet.org/blog/its-the-end-of-the-pxr-challenge-as-we-know-it-and-i-feel-fine/;
Zenodo 10.5281/zenodo.21786098 is the archive of that post, not of the structures). Entries `x00242-1` and `x00358-1` from
`open_challenge_set_part1_fragments`.

**Permission.** OpenADMET confirmed to the project on 2026-11-03 that the PXR examples may be used
in this test set. The post itself states no licence for the structures.

## Files

| file | content |
|---|---|
| `x00242-1/x00242-1.pdb` | carboxylic acid `O=C(O)Cc1cc(Cl)cc(Cl)c1`, one `LIG` (A 701) |
| `x00242-1/EE_1_L17.cif` | restraint CIF, verbatim (C–O bonds typed `deloc`) |
| `x00358-1/x00358-1.pdb` | indole `CNC(=O)c1cccc2cc[nH]c12`, two `LIG` copies (A 701, A 801) |
| `x00358-1/DSI_1_F19.cif` | restraint CIF, verbatim |
| `*/smiles.txt` | verbatim |
| `x00358-1/x00358-1_with_h.pdb` | derived: RDKit hydrogens (H1–H10, `AddHs(addCoords=True)`) after A 801's heavy atoms |
| `x00358-1/x00358-1_altloc.pdb` | derived: A 701 atoms C1, N1, C2 split into altlocs A/B (occupancy 0.5 each, B shifted +0.3 Å in x) |
| `x00242-1/x00242-1_deposited_h.pdb` | derived: the trimmed file plus the raw file's refinement hydrogens on A 701 (H1–H5, lines verbatim) |

## Trimming

From each raw `<entry>.pdb`, `make_fixtures.py` keeps:

- the header records (`REMARK`, incl. `REMARK 3` resolution, `CRYST1`, `SCALE`), verbatim;
- chain A only: its `LIG` residues and the protein residues with any atom within 8 Å of a
  `LIG` atom, original lines verbatim (serial numbers not renumbered);
- heavy atoms only. The raw files carry refinement hydrogens on the ligands (and on DMS); they
  are dropped so the hydrogen cases are the explicit `_with_h` and `_deposited_h` variants.

Dropped: chain B, waters, DMS, protein residues further away and the original `TER` records
(one `TER` is written after the protein).

Regenerate: `pixi run python src/tests/fixtures/ligand_inputs/make_fixtures.py --raw-dir <dir>`.

## Predicted structures (`predicted/`)

**Source.** OpenFold3 predictions shared by a pipeline user in a bug report: their structures were
dropped by `prepare-inputs` with `LigandMatchError` because distance-based bonding added a bond
across a four-membered ring. The files are verbatim (model 1, pLDDT in `B_iso_or_equiv`); each
has one protein chain A and one ligand `LIG0` with its bonds in `chem_comp_bond` and no
`chem_comp_atom`.

| file | protein | ligand `LIG0` | extra bond from distances |
|---|---|---|---|
| `p021468.cif` | HDAC8 (UniProt Q9BY41) | `CC(Nc1c(NCCCCCC(=O)NO)c(=O)c1=O)C12CC3CC(CC(C3)C1)C2` (CHEMBL4244764) | both squaramide 4-ring diagonals, 1.89 and 1.95 Å |
| `p049807.cif` | METTL3 (UniProt Q86U44) | `O=C(NCc1cn2cc(CNCC34CC(C3)C4)ccc2n1)c1cc(=O)n2ccccc2n1` (CHEMBL5406441) | bicyclo[1.1.1]pentane bridgeheads, 1.71 Å |

## Heme (`heme/`)

**Source.** PDB entry 101m (sperm whale myoglobin with heme, CC0), taken from atomworks'
test file `tests/data/io/101m_arginine_nh1nh2_swapped.cif`. In that file the NH1/NH2 names of
Arg 45 and Arg 118 are swapped on purpose; they are swapped back here (NH1 cis to CD, as in the
PDB).

| file | content |
|---|---|
| `heme/101m.pdb` | chain A only, model 1, first altloc, heavy atoms only; protein, `HEM` A 155 and `NBN`; waters and sulfate dropped |

## Iron-sulfur cluster (`fes/`)

**Source.** PDB entry 1fdn (2[4Fe-4S] ferredoxin from *Clostridium acidurici*, CC0), downloaded
from RCSB. `fes/1fdn_sf4.pdb` holds the eight `HETATM` lines of `SF4` A 56, verbatim. In the CCD's
SF4, FE*k* is bonded to every S except S*k*.
