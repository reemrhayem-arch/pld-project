"""Python classes for detected objects."""
from dataclasses import asdict, dataclass


@dataclass(repr=False)
class DetectedObject:
    """Base class for one detection with three computed attributes."""

    label: str
    confidence: float
    bbox: tuple
    color: str
    size: str
    position: str

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(color={self.color}, size={self.size}, "
                f"position={self.position}, confidence={self.confidence:.2f})")

    def to_dict(self) -> dict:
        """Return the object as a JSON-serialisable dictionary."""
        return asdict(self)


_CLASSES: dict[str, type] = {}


def make_class(label: str) -> type:
    """Create (once) a subclass of DetectedObject with type(), e.g. 'traffic light' -> TrafficLight."""
    name = "".join(part.capitalize() for part in label.split())
    if name not in _CLASSES:
        _CLASSES[name] = type(name, (DetectedObject,), {})
    return _CLASSES[name]
