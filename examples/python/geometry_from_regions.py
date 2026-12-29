"""Build regions from surfaces, ask what they contain and plot a slice."""
import yamc

# Six planes make a cube 10 cm across: below one of each pair, above the other.
sides = [
    (yamc.Plane(axis=axis, offset=-5), yamc.Plane(axis=axis, offset=5)) for axis in "xyz"
]
cube = sides[0][0].above & sides[0][1].below
for low, high in sides[1:]:
    cube &= low.above & high.below

# `&` is both, `|` either and `~` not. A ball with a hole drilled through it:
hole = yamc.Cylinder(axis="z", radius=1).below
ball = yamc.Sphere(radius=3).below & ~hole
rest = cube & ~ball

for name, region in [("cube", cube), ("ball", ball), ("rest", rest)]:
    box = region.bounding_box()
    print(f"{name}: from {box.lower_left} to {box.upper_right}, "
          f"contains the origin: {region.contains((0, 0, 0))}")

geometry = yamc.Geometry([yamc.Cell(region=ball), yamc.Cell(region=rest)])
geometry.plot(basis="xz").to_png("regions.png")
print("Wrote regions.png")
