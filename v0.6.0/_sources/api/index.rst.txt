=============
API reference
=============

The twin
========

.. currentmodule:: de_twin

.. autosummary::
   :toctree: generated
   :nosignatures:

   twin.DigitalTwin
   clock.Clock
   clock.ManualClock
   processing.Processor

Shared state
============

.. autosummary::
   :toctree: generated
   :nosignatures:

   state.MicroscopeState
   state.AcquisitionRequest
   state.ScanRequest
   state.HolderState
   state.FrameMeta
   state.ExposureMode
   state.RenderMode

Column and corrector
====================

.. autosummary::
   :toctree: generated
   :nosignatures:

   column.Column
   column.MirrorColumn
   column.ColumnAdapter
   column.SoapTemChannelClient
   column.corrector.Corrector
   column.lowdose.LowDose
   column.lowdose.LowDoseArea
   column.ColumnRefused
   column.CorrectorError
   column.MeasurementResult
   column.CorrectorUnit
   column.SoapError
   optics.aberrations.Aberrations

Viewing screen
==============

.. autosummary::
   :toctree: generated
   :nosignatures:

   screen_camera.ScreenCamera
   screen_camera.ScreenCameraConfig
   screen_camera.ScreenFrame
   screen_camera.CameraFootprint

Specimen and crystals
=====================

.. autosummary::
   :toctree: generated
   :nosignatures:

   specimen.Specimen
   specimen.SpecimenConfig
   specimen.from_name
   specimen.SpecimenOptions
   specimen.load_specimen
   specimen.save_specimen
   specimen.register_preparation
   specimen.load_plugin
   specimen.Preparation
   specimen.ThicknessPreparation
   specimen.ThicknessMapPreparation
   specimen.material_by_name
   specimen.BulkSurface
   specimen.BulkSurfaceConfig
   specimen.BulkPhase
   crystal.library.CrystalLibrary

Detector
========

.. autosummary::
   :toctree: generated
   :nosignatures:

   detector.CameraModel
   detector.Detector
   detector.camera

Holders
=======

.. autosummary::
   :toctree: generated
   :nosignatures:

   holder.connect_holder
   holder.SimHeatingHolder
   holder.ImpulseFollower

Optics and rendering
====================

.. autosummary::
   :toctree: generated
   :nosignatures:

   optics.derive_optics
   optics.OpticsConfig
   optics.Calibration
   optics.realism.ColumnRealism
   optics.serialem.ColumnDefinition
   optics.serialem.to_serialem
   optics.serialem.from_serialem
   render.Renderer
   render.RenderConfig

Faces (serving the twin)
========================

.. autosummary::
   :toctree: generated
   :nosignatures:

   faces.temchannel_soap.TemChannelServer
   faces.screen_capture.ScreenCapture
   faces.deapi_server.TwinDeapiServer
   faces.shm_face.ShmFace
   faces.control.ControlServer
   faces.control.TwinController
   faces.control.handle_message
   transport.shm.FrameProducer
   transport.shm.FrameConsumer

Control, microscope and testing
===============================

.. autosummary::
   :toctree: generated
   :nosignatures:

   control.TwinControl
   control.ControlError
   microscope.connect
   testing.served_twin
   testing.ServedTwin

EBSD
====

.. autosummary::
   :toctree: generated
   :nosignatures:

   ebsd.EbsdGeometry
   ebsd.EbsdRenderer
   ebsd.MasterPattern
   ebsd.build_master
   ebsd.convert_pc
   ebsd.load_master_pattern
   ebsd.write_emsoft
   specimen.indent.Indent
