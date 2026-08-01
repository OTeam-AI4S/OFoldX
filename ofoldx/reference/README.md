# Reference Data

OFoldX uses reference data to interpret chemical components, crystallographic symmetry, and shared rotation tables.

- [CCD](ccd): Build and use chemical component dictionaries.
- IGSO(3) uses `igso3.safetensors` from the configured dataset. Set `OFOLDX_IGSO3_ARTIFACT` to the local file for offline use.
- [Space groups](space_groups): Read the bundled crystallographic operation table or build a new one.
