#ifndef _NPY_PRIVATE__EXTOBJ_H_
#define _NPY_PRIVATE__EXTOBJ_H_

#include <numpy/ndarraytypes.h>  /* for NPY_NO_EXPORT */
#include <numpy/npy_math.h>


/*
 * Represent the current ufunc error (and buffer) state.  we are using a
 * capsule for now to store this, but it could make sense to refactor it into
 * a proper (immutable) object.
 * NOTE: Part of this information should be integrated into the public API
 *       probably.  We expect extending it e.g. with a "fast" flag.
 *       (although the public only needs to know *if* errors are checked, not
 *       what we do with them, like warn, raise, ...).
 */
typedef struct {
    int errmask;
    npy_intp bufsize;
    PyObject *pyfunc;
} npy_extobj;


/* Clearing is only `pyfunc` XDECREF, but could grow in principle */
static inline void
npy_extobj_clear(npy_extobj *extobj)
{
    Py_XDECREF(extobj->pyfunc);
}

#define UFUNC_SHIFT_INEXACT 12
#define UFUNC_MASK_INEXACT (0x07 << UFUNC_SHIFT_INEXACT)

/*
 * Clear the floating-point flags before a loop. The inexact flag is set by
 * nearly every operation, so it is cleared only when its errstate asks.
 */
static inline void
npy_clear_ufunc_fperr(int errmask, char *param)
{
    npy_clear_floatstatus_barrier(param);
    if (errmask & UFUNC_MASK_INEXACT) {
        npy_clear_floatstatus_inexact();
    }
}

NPY_NO_EXPORT int
_check_ufunc_fperr(int errmask, const char *ufunc_name);

NPY_NO_EXPORT int
_get_bufsize_errmask(int *buffersize, int *errormask);


NPY_NO_EXPORT int
init_extobj(void);

/*
 * Private Python exposure of the extobj.
 */
NPY_NO_EXPORT PyObject *
extobj_make_extobj(PyObject *NPY_UNUSED(mod),
        PyObject *const *args, Py_ssize_t len_args, PyObject *kwnames);

NPY_NO_EXPORT PyObject *
extobj_get_extobj_dict(PyObject *mod, PyObject *NPY_UNUSED(noarg));

#endif
