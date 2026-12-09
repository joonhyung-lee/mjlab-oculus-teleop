# ALOHA tabletop assets

- ALOHA arm XML, meshes, and textures come from [google-deepmind/aloha_sim](https://github.com/google-deepmind/aloha_sim/tree/bacf7cb6af81f7666e65c85f5710fe5b4340ee2c/aloha_sim/assets/aloha). Both upstream licenses are included in `aloha/`.
- The cube default comes from [OCBench](https://github.com/seohongpark/ocbench/blob/ab6a2c2602b9ac2196e786aea7b7fab2fe779d98/ocbench/descriptions/cube_outer.xml). The two bodies in `aloha/stacking.xml` use its 40 mm geometry, density, and contact solver settings. The second cube changes color for visibility.
- `aloha/stacking.xml` defines the table, lighting, camera, cube start positions, and stack area.
