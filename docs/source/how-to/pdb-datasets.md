# Prepare a dataset from PDB files

> **Prototype.** This route works, but involves several manual steps and is likely to change.

This guide applies if your structures:

- are `.pdb` files,
- are predicted by OpenFold3 or another structure predictor, or
- have ligands under placeholder names such as `LIG`.

mmCIF files with CCD ligands do not need it, and can be passed to `finetune-pipeline` directly.

`prepare-inputs` converts your files into mmCIFs that `finetune-pipeline` accepts. It is a separate command, run before the pipeline.

## Predicted structures

mmCIF files written by OpenFold3 and other structure predictors also need `prepare-inputs`. They lack fields that `finetune-pipeline` requires, such as `entity_poly` and a release date, and their ligands have names such as `LIG0` that are not CCD codes.

Prepare them like any other input. In the ligand table, give each ligand's residue name as it appears in the file (for example `LIG0`) and its SMILES. A restraint CIF is not needed: `prepare-inputs` reads the ligand's bonds from the file's own `chem_comp_bond` rows. Set `--release-date` to the date you want template cutoffs measured from, since a predicted structure has none.

## 1. Choose your chains

`prepare-inputs` keeps every chain. If your crystal structures contain copies that you do not want to train on, you can remove them from the files beforehand.

## 2. Write a ligand table

The ligand table is a CSV with one row for each combination of structure and ligand residue name. The SMILES is the only source of the ligand's bond orders.

```text
structure_id,res_name,smiles,restraint_cif
x00086-1,LIG,ClC=1C=CC=2OC(=O)NC2C1,restraints/EE_1_F08.cif
x00242-1,LIG,OC(=O)CC=1C=C(Cl)C=C(Cl)C1,
```

| Column | Required | Meaning |
|---|---|---|
| `structure_id` | Yes | The input file's name without its suffix |
| `res_name` | Yes | The ligand's residue name in that file |
| `smiles` | Yes | The ligand's chemistry, as one molecule. Metal–ligand bonds can be written as dative bonds, for example `[Fe]<-[N]` in heme |
| `restraint_cif` | No | A restraint CIF from eLBOW, GRADE or AceDRG. Only its bonds are used |

The SMILES gives the ligand's bond orders, but `prepare-inputs` first needs to know which atoms are bonded. It takes these bonds from the first of:

1. The `restraint_cif`, if the row gives one.
2. The input file's own `chem_comp_bond` rows for the ligand, if it is an mmCIF that has them. Structure predictors such as OpenFold3 write these for their ligands.
3. The distances between the ligand's atoms.

Distances can add a bond that is not there, when two atoms sit unusually close together. This happens in strained rings such as bicyclo[1.1.1]pentane and cyclobutane, and in predicted poses with distorted geometry. `prepare-inputs` drops any distance-inferred bond that the SMILES does not have, and logs which ones it dropped. A bond that the SMILES needs but the distances do not give, or an extra bond in a restraint CIF or `chem_comp_bond`, is still an error, and the structure is dropped with a `LigandMatchError`.

## 3. Write a construct file

The construct file gives the full crystallised sequence, including unmodelled residues, in FASTA format. It is required for any chain with gaps in its residue numbering.

```text
>my_protein_construct
MKTAYIAKQRQISFVKSHFSRQ
```

## 4. Run `prepare-inputs`

```bash
pixi run prepare-inputs \
  --input-dir <dir-of-pdb-or-cif> \
  --ligands ligands.csv \
  --constructs constructs.fasta \
  --output-dir <cif-dir> \
  --release-date 2026-01-01
```

`--release-date` should be the date the structure was solved. Templates must have been released at least 60 days before this date.

## 5. Check what was dropped

A structure that cannot be prepared is left out, and the remaining structures are processed as usual. Each dropped structure prints a `WARNING: dropped <id>` line, and is listed with its reason in `<cif-dir>/prepare_dropped.json`.

Common reasons include:

- A SMILES does not fit the ligand's atoms.
- A chain has gaps and no construct fits it.
- A placeholder ligand such as `LIG` is not in the table.

## 6. Run the pipeline

Pass the `prepare-inputs` output directory to the pipeline as `--cif-dir`. The report reads the records that `prepare-inputs` wrote there.

```bash
pixi run finetune-pipeline \
  --cif-dir <cif-dir> \
  --output-dir <output-dir> \
  --organized-msa-dir <organized-msa-dir> \
  --name <dataset-name>
```

The report checks each ligand against its SMILES, and lists any release dates that were set to a default under Input structures.

## Limitations

| Limitation | Effect |
|---|---|
| **Chains with gaps need a construct** | Without one, the structure is dropped with a reason. See [CA gaps and construct sequences](../explanation/design-decisions.md#ca-gaps-and-construct-sequences). |
| **Constructs are for proteins** | Unmodelled residues in a DNA or RNA construct are written as `UNK`. |
| **`.cif` sequences are not read** | `prepare-inputs` ignores any sequence already in a `.cif` file. If the chain has gaps, you can provide its sequence with `--constructs`. |
