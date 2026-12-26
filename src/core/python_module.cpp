#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "simulation/run/run.h"
#include "gpu/context.h"

#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>

namespace
{
class Released_Gil
{
    PyThreadState* state = PyEval_SaveThread();

  public:
    Released_Gil() = default;
    ~Released_Gil() { PyEval_RestoreThread(state); }
    Released_Gil(const Released_Gil&) = delete;
    Released_Gil& operator=(const Released_Gil&) = delete;
};

std::mutex simulation_mutex;

PyObject* check_device(PyObject*, PyObject*)
{
    try
    {
        BioFVM::check_device();
        Py_RETURN_NONE;
    }
    catch (const std::exception& error)
    {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}

PyObject* with_model(PyObject* model, const PhysiCell::Run_Options* options)
{
    // Hold immutable bytes across the GIL release. PyBytes_FromObject reuses
    // bytes and snapshots mutable exporters such as bytearray.
    PyObject* encoded = PyBytes_FromObject(model);
    if (!encoded) return nullptr;
    const std::unique_ptr<PyObject, decltype(&Py_DecRef)> owner(encoded, Py_DecRef);
    char* data = nullptr;
    Py_ssize_t size = 0;
    if (PyBytes_AsStringAndSize(encoded, &data, &size) < 0)
        return nullptr;

    try
    {
        const std::span buffer(reinterpret_cast<const std::uint8_t*>(data), static_cast<std::size_t>(size));
        Released_Gil release;
        const std::scoped_lock lock(simulation_mutex);
        if (options)
            PhysiCell::run_simulation(buffer, *options);
        else
            PhysiCell::validate_model(buffer);
    }
    catch (const std::invalid_argument& error)
    {
        PyErr_SetString(PyExc_ValueError, error.what());
        return nullptr;
    }
    catch (const std::bad_alloc&)
    {
        return PyErr_NoMemory();
    }
    catch (const std::exception& error)
    {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
    catch (...)
    {
        PyErr_SetString(PyExc_RuntimeError, "Unknown PhysiCell engine error");
        return nullptr;
    }
    Py_RETURN_NONE;
}

PyObject* validate_flatbuffer(PyObject*, PyObject* model)
{
    return with_model(model, nullptr);
}

PyObject* simulate_flatbuffer(PyObject*, PyObject* args)
{
    PyObject* model = nullptr;
    const char* directory = nullptr;
    PyObject* resume = nullptr;
    double interval = 0;
    int snapshots = -1, legacy_format = 0, devices = 0, host_columns = 0;
    unsigned long long host_volume_slots = 0, capacity = 0;
    if (!PyArg_ParseTuple(args, "OyOdipiKKp:simulate_flatbuffer",
                          &model, &directory, &resume, &interval, &snapshots, &legacy_format,
                          &devices, &host_volume_slots, &capacity, &host_columns))
        return nullptr;
    const auto* resume_path = resume == Py_None ? nullptr : PyBytes_AsString(resume);
    if (resume != Py_None && !resume_path)
        return nullptr;
    if (host_volume_slots > std::numeric_limits<std::size_t>::max() ||
        capacity > std::numeric_limits<std::size_t>::max() || devices < 0)
    {
        PyErr_SetString(PyExc_ValueError, "Simulation options exceed the native range");
        return nullptr;
    }

    try
    {
        PhysiCell::Run_Options options;
        options.output_directory = directory;
        if (resume_path)
            options.resume_from = resume_path;
        if (interval > 0)
        {
            options.checkpoint_interval = interval;
            options.checkpoint_path = std::filesystem::path(directory) / "latest.pc";
        }
        if (snapshots >= 0)
            options.snapshots = snapshots != 0;
        if (legacy_format)
            options.snapshot_format = PhysiCell::Snapshot_Format::legacy;
        if (devices)
            options.devices = static_cast<unsigned int>(devices);
        if (capacity)
            options.cell_capacity = static_cast<std::size_t>(capacity);
        options.host_volume_slots = static_cast<std::size_t>(host_volume_slots);
        if (host_columns)
            options.host_columns = true;

        return with_model(model, &options);
    }
    catch (const std::bad_alloc&)
    {
        return PyErr_NoMemory();
    }
    catch (const std::exception& error)
    {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}

PyMethodDef methods[] = {
    {"check_device", check_device, METH_NOARGS, "Raise if the linked backend has no usable device."},
    {"validate_flatbuffer", validate_flatbuffer, METH_O, "Prepare a packed model without running it."},
    {"simulate_flatbuffer", simulate_flatbuffer, METH_VARARGS, "Run a packed model."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_native", nullptr, -1, methods, nullptr, nullptr, nullptr, nullptr,
};
}

PyMODINIT_FUNC PyInit__native()
{
    return PyModule_Create(&module);
}
