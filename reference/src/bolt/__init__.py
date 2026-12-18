"""Pluma's reference implementation on toy scenes: cells that answer rays from their own content, the field on the
cells' faces and its solve, the camera's read-out, and a global path tracer on the same scenes as the control.

Modules:
  guard         the number type, the device, the content-access guard and its counters
  geometry      primitives with exact intersections, materials and their sampling, ray-box helpers
  face_bins     the position and direction bins of a cell face
  keyed_random  random numbers keyed by what they decide (matched estimators)
  toy_room      the toy room of the cell-contract study, and its split into cells
  path_tracer   the global reference path tracer, the camera, per-pixel statistics, picture comparison
  cells         ray cells: the contract's queries answered from a cell's own content
  world         the global algorithm over the cells and the traced renderers
  field         the field mode: field forms, source by deposit, the solve, the read
  stored        cells that keep only a field form (a table on their face bins)
  analysis      pooling, per-class differences and the spatial character of an error map
"""
