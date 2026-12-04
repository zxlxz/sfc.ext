#include "sfc/math/ndarray.h"
#include "sfc/io/bytes.h"
#include "sfc/fs/file.h"
#include "sfc/serde/json.h"

namespace sfc::math {

namespace {

template <class T>
auto npy_type() -> char {
  if constexpr (trait::sint_<T>) return 'i';
  if constexpr (trait::uint_<T>) return 'u';
  if constexpr (trait::flt_<T>) return 'f';
}

}  // namespace

struct NpyHead {
  static constexpr u8 kMaxDim = 8;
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
  auto dict_str() const -> String {
    const auto pad_str = Str{"                                                               \n"};

    auto descr = fmt::XFmt{[&](auto& f) { f.write_fmt({"<{}{}>", _type, u32(_size)}); }};
    auto shape = fmt::XFmt{[&](auto& f) {
      f.write_str("(");
      for (auto n : Slice{_shape, _ndim}) {
        f.write_fmt({"{},", n});
      }
      f.write_str(")");
    }};

    auto s = string::format("{'descr': '{}', 'fortran_order': False, 'shape': {}}", descr, shape);

    const auto n = s.len();
    s.push_str(pad_str[{n & 63, 64}]);

    return s;
  }
};

template <class T>
auto save_npy(Str path, Slice<const u32> shape, Slice<const T> data) -> io::Result<> {
  auto file = _TRY(fs::File::create(path));

  // magic, version
  const u8 magic_ver[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
  _TRY(file.write_all(magic_ver));

  // header dict
  const auto head = NpyHead::with_shape<T>(shape);
  const auto head_str = head.dict_str();
  const auto head_len = static_cast<u16>(head_str.len());
  _TRY(file.write_all(io::bytes_of(head_len)));
  _TRY(file.write_str(head_str));

  // data
  const auto data_bytes = io::cast_bytes(data);
  _TRY(file.write_all(data_bytes));

  return Ok{};
}

template auto save_npy(Str, Slice<const u32> shape, Slice<const i8>) -> io::Result<>;
template auto save_npy(Str, Slice<const u32> shape, Slice<const i16>) -> io::Result<>;
template auto save_npy(Str, Slice<const u32> shape, Slice<const i32>) -> io::Result<>;
template auto save_npy(Str, Slice<const u32> shape, Slice<const i64>) -> io::Result<>;

template auto save_npy(Str, Slice<const u32> shape, Slice<const u8>) -> io::Result<>;
template auto save_npy(Str, Slice<const u32> shape, Slice<const u16>) -> io::Result<>;
template auto save_npy(Str, Slice<const u32> shape, Slice<const u32>) -> io::Result<>;
template auto save_npy(Str, Slice<const u32> shape, Slice<const u64>) -> io::Result<>;

template auto save_npy(Str, Slice<const u32> shape, Slice<const f32>) -> io::Result<>;
template auto save_npy(Str, Slice<const u32> shape, Slice<const f64>) -> io::Result<>;

}  // namespace sfc::math
