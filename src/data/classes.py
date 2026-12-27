"""Names and descriptions of the 43 GTSRB classes, indexed by official class id."""

CLASSES: list[tuple[str, str]] = [
    ('Speed limit 20 km/h', 'Do not drive faster than 20 km/h.'),  # 0
    ('Speed limit 30 km/h', 'Do not drive faster than 30 km/h.'),  # 1
    ('Speed limit 50 km/h', 'Do not drive faster than 50 km/h.'),  # 2
    ('Speed limit 60 km/h', 'Do not drive faster than 60 km/h.'),  # 3
    ('Speed limit 70 km/h', 'Do not drive faster than 70 km/h.'),  # 4
    ('Speed limit 80 km/h', 'Do not drive faster than 80 km/h.'),  # 5
    ('End of 80 km/h limit', 'The 80 km/h speed limit no longer applies.'),  # 6
    ('Speed limit 100 km/h', 'Do not drive faster than 100 km/h.'),  # 7
    ('Speed limit 120 km/h', 'Do not drive faster than 120 km/h.'),  # 8
    ('No passing', 'Overtaking other motor vehicles is prohibited.'),  # 9
    ('No passing for trucks', 'Vehicles over 3.5 t must not overtake.'),  # 10
    ('Right-of-way at next intersection', 'You have priority at the next intersection only.'),  # 11
    ('Priority road', 'You are on a priority road and have right-of-way at intersections.'),  # 12
    ('Yield', 'Give way to traffic on the road you are joining or crossing.'),  # 13
    ('Stop', 'Come to a complete stop and give way before continuing.'),  # 14
    ('No vehicles', 'The road is closed to all vehicles in both directions.'),  # 15
    ('Trucks prohibited', 'Vehicles over 3.5 t are not allowed.'),  # 16
    ('No entry', 'You must not enter from this side, usually a one-way street.'),  # 17
    ('General caution', 'A hazard lies ahead. Slow down and be alert.'),  # 18
    ('Dangerous curve left', 'A sharp bend to the left is ahead.'),  # 19
    ('Dangerous curve right', 'A sharp bend to the right is ahead.'),  # 20
    ('Double curve', 'Several bends in succession are ahead.'),  # 21
    ('Bumpy road', 'Uneven road surface ahead.'),  # 22
    ('Slippery road', 'The road may be slippery. Reduce speed.'),  # 23
    ('Road narrows on the right', 'The carriageway gets narrower from the right.'),  # 24
    ('Road work', 'Construction ahead. Slow down and watch for workers.'),  # 25
    ('Traffic signals', 'Traffic lights ahead.'),  # 26
    ('Pedestrians', 'Watch for people crossing.'),  # 27
    ('Children crossing', 'Children may be on or near the road.'),  # 28
    ('Bicycles crossing', 'Cyclists may cross ahead.'),  # 29
    ('Beware of ice or snow', 'Risk of icy or snowy road surface.'),  # 30
    ('Wild animals crossing', 'Animals may run onto the road.'),  # 31
    ('End of all limits', 'Previous speed and passing restrictions end.'),  # 32
    ('Turn right ahead', 'You must turn right.'),  # 33
    ('Turn left ahead', 'You must turn left.'),  # 34
    ('Ahead only', 'You must continue straight on.'),  # 35
    ('Go straight or right', 'Only straight on or right turns are allowed.'),  # 36
    ('Go straight or left', 'Only straight on or left turns are allowed.'),  # 37
    ('Keep right', 'Pass the obstacle or island on its right side.'),  # 38
    ('Keep left', 'Pass the obstacle or island on its left side.'),  # 39
    ('Roundabout mandatory', 'Follow the roundabout in the indicated direction.'),  # 40
    ('End of no passing', 'Overtaking is allowed again.'),  # 41
    ('End of no passing for trucks', 'Trucks may overtake again.'),  # 42
]


def class_name(class_id: int) -> str:
    return CLASSES[class_id][0]


def class_description(class_id: int) -> str:
    return CLASSES[class_id][1]
