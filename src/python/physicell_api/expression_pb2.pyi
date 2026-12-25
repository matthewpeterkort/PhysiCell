from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class TranslationActivity(_message.Message):
    __slots__ = ("on_rate_per_min", "off_rate_per_min", "initial", "daughter")
    class Initial(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        INITIAL_UNSPECIFIED: _ClassVar[TranslationActivity.Initial]
        INITIAL_ON: _ClassVar[TranslationActivity.Initial]
        INITIAL_OFF: _ClassVar[TranslationActivity.Initial]
        INITIAL_STATIONARY: _ClassVar[TranslationActivity.Initial]
    INITIAL_UNSPECIFIED: TranslationActivity.Initial
    INITIAL_ON: TranslationActivity.Initial
    INITIAL_OFF: TranslationActivity.Initial
    INITIAL_STATIONARY: TranslationActivity.Initial
    class Daughter(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        DAUGHTER_UNSPECIFIED: _ClassVar[TranslationActivity.Daughter]
        DAUGHTER_INHERIT: _ClassVar[TranslationActivity.Daughter]
        DAUGHTER_STATIONARY: _ClassVar[TranslationActivity.Daughter]
    DAUGHTER_UNSPECIFIED: TranslationActivity.Daughter
    DAUGHTER_INHERIT: TranslationActivity.Daughter
    DAUGHTER_STATIONARY: TranslationActivity.Daughter
    ON_RATE_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    OFF_RATE_PER_MIN_FIELD_NUMBER: _ClassVar[int]
    INITIAL_FIELD_NUMBER: _ClassVar[int]
    DAUGHTER_FIELD_NUMBER: _ClassVar[int]
    on_rate_per_min: float
    off_rate_per_min: float
    initial: TranslationActivity.Initial
    daughter: TranslationActivity.Daughter
    def __init__(self, on_rate_per_min: _Optional[float] = ..., off_rate_per_min: _Optional[float] = ..., initial: _Optional[_Union[TranslationActivity.Initial, str]] = ..., daughter: _Optional[_Union[TranslationActivity.Daughter, str]] = ...) -> None: ...

class CountedProtein(_message.Message):
    __slots__ = ("initial_molecules",)
    INITIAL_MOLECULES_FIELD_NUMBER: _ClassVar[int]
    initial_molecules: int
    def __init__(self, initial_molecules: _Optional[int] = ...) -> None: ...
