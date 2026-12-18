"""DE-Server's reference reports on the deapi face: ``Reference - Dark``, ``Reference -
Integrating Gain``, ``Reference - Counting Gain`` and ``Reference - Vacuum``, and the 701/702 of
``System Status``, all read from the twin's reference store (:class:`de_twin.processing.Processor`).

A report is ``Processor::GetRefStatus`` (ProcRef.cpp): "None" without a reference matching the
current settings, else "Applied (<file>)" or "Valid (<file>)". The file is the name DE-Server
would have saved the reference under; the twin writes no file.

Applied is a flag per reference, as ``Image::IsApplied`` is on DE-Server: each acquisition that
reads the camera sets it to whether that acquisition corrects with the reference
(``Processor::SetupFrameProcessor``), and nothing else touches it. A settings change only moves
the report to the reference that now matches, so it can read "Applied" for a reference the next
acquisition has yet to load, exactly as DE-Server's does.

With ``Simulator Auto References`` On the twin measures a missing dark or gain on first use, so
a dark or integrating gain it has yet to measure reads "Applied (twin_auto_<kind>_ref)", not
"None": the reference the next acquisition makes and corrects with.

The twin counts in hardware only (processed as integrating, as DE-Server processes an Apollo's
frames) and corrects no scan with a vacuum reference, so ``Reference - Counting Gain`` and
``Reference - Vacuum`` are present per license but stay "None", and System Status has no
703/704/705.
"""

from __future__ import annotations

from ..state import AcquisitionRequest, ExposureMode
from .camera_health import STATUS_DARK_REFERENCE_MISSED, STATUS_GAIN_REFERENCE_MISSED, STATUS_OK
from .deapi_compat import DynamicProperty
from .deapi_request import camera_in_scan, model_counting

#: The exposure modes that need a dark reference, and those that also need a gain reference,
#: with DE-Server's default ``Image Processing - Flatfield Correction`` of "Dark and Gain"
#: (``Params::NeedDarkRef`` / ``NeedGainRef``).
NEEDS_DARK = (ExposureMode.TRIAL, ExposureMode.GAIN, ExposureMode.NORMAL, ExposureMode.VACUUM)
NEEDS_GAIN = (ExposureMode.NORMAL, ExposureMode.VACUUM)
NO_REFERENCE = "None"


def reference_report(name: str, applied: bool) -> str:
    """``Processor::GetRefStatus``: the report for a reference file ``name`` ("" for none)."""
    if not name:
        return NO_REFERENCE
    return f"{'Applied' if applied else 'Valid'} ({name})"


def licensed(value: str) -> bool:
    """DE-Server's test of a license: its value starts with "Valid"."""
    return str(value).startswith("Valid")


class ReferenceReportsMixin:
    """``Reference - Dark`` / ``Integrating Gain`` / ``Counting Gain`` / ``Vacuum``, and the
    reference part of ``System Status``. Needs ``self.licenses`` (installed with the camera
    health) and ``self.auto_references``."""

    def _install_reference_reports(self) -> None:
        self._applied = {"dark": False, "gain": False}
        reports = [
            ("Reference - Dark", lambda: self.reference_report("dark")),
            ("Reference - Integrating Gain", lambda: self.reference_report("gain")),
        ]
        # ProcProp.cpp: a counting gain with the counting license or a counting camera, a
        # vacuum reference with the 4D STEM license.
        if licensed(self.licenses["Event Counting"]) or model_counting(self.twin):
            reports.append(("Reference - Counting Gain", lambda: NO_REFERENCE))
        if licensed(self.licenses["4D STEM Workflow"]):
            reports.append(("Reference - Vacuum", lambda: NO_REFERENCE))
        for name, getter in reports:
            self._put(DynamicProperty(name, getter, category="Advanced"))

    def _reference_name(self, kind: str, request: AcquisitionRequest) -> str:
        """The file of the ``kind`` ("dark" or "gain") reference matching ``request``, or ""."""
        processor = getattr(self.twin, "processor", None)
        if processor is None:
            return ""
        find = processor.dark_reference if kind == "dark" else processor.gain_reference
        reference = find(request)
        return reference.name if reference is not None else ""

    def reference_report(self, kind: str) -> str:
        name = self._reference_name(kind, self.request())
        if not name and self.auto_references and getattr(self.twin, "processor", None) is not None:
            # With Simulator Auto References On the twin measures a missing reference on the
            # next acquisition and corrects with it: reporting None would refuse a client's
            # run for a reference the twin is about to apply.
            return reference_report(f"twin_auto_{kind}_ref", True)
        return reference_report(name, self._applied[kind])

    def apply_references(self, request: AcquisitionRequest) -> None:
        """An acquisition is set up (``Processor::SetupFrameProcessor``): each reference is
        applied if this acquisition corrects with it, and not applied otherwise. A scan without
        the camera sets nothing up."""
        if not camera_in_scan(self.__getitem__):
            return
        mode = request.exposure_mode
        self._applied["dark"] = mode != ExposureMode.DARK and bool(self._reference_name("dark", request))
        self._applied["gain"] = mode in NEEDS_GAIN and bool(self._reference_name("gain", request))

    def _reference_status(self) -> str:
        """701/702 as ``Processor::GetSystemStatus`` composes them, from the reports' own state.
        With ``Simulator Auto References`` On a missing reference is measured on first use, so
        none is ever missing; a twin without a reference store corrects nothing and misses
        nothing."""
        if getattr(self.twin, "processor", None) is None or self.auto_references:
            return STATUS_OK
        if not camera_in_scan(self.__getitem__):
            return STATUS_OK
        request = self.request()
        if request.exposure_mode in NEEDS_DARK and not self._reference_name("dark", request):
            return STATUS_DARK_REFERENCE_MISSED
        if request.exposure_mode in NEEDS_GAIN and not self._reference_name("gain", request):
            return STATUS_GAIN_REFERENCE_MISSED
        return STATUS_OK
