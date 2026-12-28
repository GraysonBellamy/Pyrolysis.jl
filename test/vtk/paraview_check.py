# Open each time index the VTK writer's test wrote and check, at every time,
# the cell and point counts, the arrays, the times, the temperature range,
# the cells' total area or volume (a wrongly ordered cell has a zero or
# negative measure; a meridian section's is its area in the (r, z) plane) and
# the field data naming the coordinate system and the measure at that time,
# against the figures the test wrote to expected.json.
#
# Run, after `julia --project=test/vtk test/vtk/runtests.jl DIR`:
#   pvpython test/vtk/paraview_check.py DIR
import json
import os
import sys

from paraview import servermanager
from paraview.simple import CellSize, OpenDataFile, UpdatePipeline


def close(a, b, rtol):
    return abs(a - b) <= rtol * max(abs(a), abs(b))


directory = sys.argv[1]
with open(os.path.join(directory, "expected.json")) as f:
    cases = json.load(f)

for case in cases:
    reader = OpenDataFile(os.path.join(directory, case["pvd"]))
    times = list(reader.TimestepValues)
    assert len(times) == len(case["times"]), (case["name"], times)
    assert all(close(a, b, 1e-15) or a == b for a, b in zip(times, case["times"])), times
    size = CellSize(Input=reader)
    measure = "Area" if case["dimension"] == 2 else "Volume"
    for k, t in enumerate(times):
        UpdatePipeline(t, reader)
        names = sorted(reader.CellData.keys())
        UpdatePipeline(t, size)
        data = servermanager.Fetch(size)
        cells, points = data.GetNumberOfCells(), data.GetNumberOfPoints()
        cd = data.GetCellData()
        sizes = [cd.GetArray(measure).GetValue(i) for i in range(cells)]
        lo, hi = cd.GetArray("T").GetRange()
        fd = data.GetFieldData()
        coordinates = fd.GetAbstractArray("coordinates").GetValue(0)
        cross_section = fd.GetArray("cross_section").GetValue(0)
        print(
            "%s t %g cells %d points %d %s %.12e least %.3e T %.6f %.6f arrays %s"
            " coordinates %s cross_section %r"
            % (case["name"], t, cells, points, measure.lower(), sum(sizes),
               min(sizes), lo, hi, names, coordinates, cross_section)
        )
        assert cells == case["cells"] and points == case["points"]
        assert names == case["arrays"], names
        assert min(sizes) > 0.0
        assert close(sum(sizes), case["measure"][k], 1e-12), (sum(sizes), case["measure"][k])
        assert close(lo, case["T_min"][k], 1e-14) and close(hi, case["T_max"][k], 1e-14)
        assert coordinates == case["coordinates"], coordinates
        assert cross_section == case["cross_section"][k], cross_section
    print("%s times %s" % (case["name"], times))

print("PARAVIEW CHECK OK")
