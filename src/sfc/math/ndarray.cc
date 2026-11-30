#include "sfc/math/ndarray.h"
#include "sfc/io/bytes.h"
#include "sfc/fs/file.h"
#include "sfc/serde/json.h"

namespace sfc::math {

namespace {

template <class T>
static auto npy_type() -> char {
  if constexpr (trait::sint_<T>) return 'i';
  if constexpr (trait::uint_<T>) return 'u';
  if constexpr (trait::flt_<T>) return 'f';
}

}  // namespace

struct NpyHead {
  static constexpr u8 kMaxDim = 16;
  char _type = 0;
  u8 _size = 0;
  u8 _ndim = 0;
  u32 _shape[kMaxDim] = {0};

 public:
  template <class T>
  static auto with_shape(Slice<const u32> shape) -> NpyHead {
    sfc::assert_le(shape.len(), NpyHead::kMaxDim);

    const auto ndim = static_cast<u8>(shape.len());
    auto res = NpyHead{npy_type<T>(), sizeof(T), ndim};
    ptr::copy(shape.ptr(), res._shape, ndim);
    return res;
  }

 public:
  void fmt(auto& f) const {
    f.write_str("{");
    f.write_fmt("'descr': '<{}{}', ", _type, u32(_size));
    f.write_str("'fortran_order': False, ");
    f.write_str("'shape': (");
    for (auto s : Slice{_shape, _ndim}) {
      f.write_val(s);
    }
    f.write_str(")}");
  }

  void write_binary(auto& file) const {

  }
};

template <class T, u32 N>
auto save(Str path, const NdArray<T, N>& array) -> io::Result<>;

template <class T, u32 N>
auto load(Str path) -> io::Result<NdArray<T, N>>;

}  // namespace sfc::math
