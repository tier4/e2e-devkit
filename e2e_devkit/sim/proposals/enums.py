"""The ego state layout of the PDM simulation."""


class StateIndex:
    """Index mapping for array representation of ego states."""

    _X = 0
    _Y = 1
    _HEADING = 2
    _VELOCITY_X = 3
    _VELOCITY_Y = 4
    _ACCELERATION_X = 5
    _ACCELERATION_Y = 6
    _STEERING_ANGLE = 7
    _STEERING_RATE = 8
    _ANGULAR_VELOCITY = 9
    _ANGULAR_ACCELERATION = 10

    # Keep the public names as plain class constants.  Besides matching the
    # array API at runtime, this lets type checkers use them directly as tensor
    # indices instead of treating a class-level property as a callable.
    X: int = _X
    Y: int = _Y
    HEADING: int = _HEADING
    VELOCITY_X: int = _VELOCITY_X
    VELOCITY_Y: int = _VELOCITY_Y
    ACCELERATION_X: int = _ACCELERATION_X
    ACCELERATION_Y: int = _ACCELERATION_Y
    STEERING_ANGLE: int = _STEERING_ANGLE
    STEERING_RATE: int = _STEERING_RATE
    ANGULAR_VELOCITY: int = _ANGULAR_VELOCITY
    ANGULAR_ACCELERATION: int = _ANGULAR_ACCELERATION


    @classmethod
    def size(cls) -> int:
        valid_attributes = [
            attribute
            for attribute in dir(cls)
            if attribute.startswith("_")
            and not attribute.startswith("__")
            and not callable(getattr(cls, attribute))
        ]
        return len(valid_attributes)

