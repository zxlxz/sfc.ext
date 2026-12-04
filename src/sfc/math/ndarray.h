#pragma once

#include "sfc/core/io.h"
#include "sfc/io/bytes.h"
#include "sfc/math/ndslice.h"
#include "sfc/math/rawbuf.h"

namespace sfc::math {

template <class T, u32 N>
class [[nodiscard]] NdArray {
  using A = Allocator;
  using Buf = RawBuf<T>;
  using Inn = NdSlice<T, N>;
  Buf _buf{};
  Inn _inn{};

 public:
  static auto from_buf(Buf buf, const u32 (&shape)[N]) -> NdArray {
    auto res = NdArray{};
    res._buf = mem::move(buf);
    res._inn = Inn::with_shape(res._buf.ptr(), shape);
    return res;
  }

  static auto new_(const u32 (&shape)[N], A& alloc = A::global()) -> NdArray {
    const auto numel = Inn::with_shape(nullptr, shape).numel();
    auto buf = Buf::with_capacity(numel, alloc);
    return NdArray::from_buf(mem::move(buf), shape);
  }

  static auto new_zeroed(const u32 (&shape)[N], A& alloc = A::global()) -> NdArray {
    const auto numel = Inn::with_shape(nullptr, shape).numel();
    auto buf = Buf::with_capacity_zeroed(numel, alloc);
    return NdArray::from_buf(mem::move(buf), shape);
  }

 public:
  static constexpr auto ndim() -> u32 {
    return N;
  }

  auto allocator() -> A& {
    return _buf.allocator();
  }

  auto as_slice() const -> Slice<const T> {
    return _buf.as_slice();
  }

  auto as_mut_slice() -> Slice<T> {
    return _buf.as_mut_slice();
  }

  auto shape() const -> const u32 (&)[N] {
    return _inn._shape;
  }

 public:
  auto operator*() const -> const Inn& {
    return _inn;
  }

  auto operator*() -> Inn& {
    return _inn;
  }

  auto operator->() const -> const Inn* {
    return &_inn;
  }

  auto operator->() -> Inn* {
    return &_inn;
  }

 public:
  auto operator[](u32 idx) const -> const T& requires(N == 1) {
    return _inn[idx];
  }

  auto operator[](u32 idx) -> T& requires(N == 1) {
    return _inn[idx];
  }

  auto operator[](u32 idx) const -> NdSlice<T, N - 1> requires(N > 1) {
    return _inn[idx];
  }

  auto operator[](u32 idx) -> NdSlice<T, N - 1> requires(N > 1) {
    return _inn[idx];
  }

  auto get(const u32 (&idx)[N]) const -> T {
    return _inn.get(idx);
  }

  void set(const u32 (&idx)[N], T val) {
    _inn.set(idx, val);
  }

  void for_each(auto&& f) const {
    _inn.for_each(f);
  }

  void for_each_mut(auto&& f) {
    _inn.for_each_mut(f);
  }

  void fill_with(auto&& f) {
    _inn.fill_with(f);
  }

 public:
  void fmt(auto& f) const {
    _inn.fmt(f);
  }

  auto read_from(auto& r) -> io::Result<> {
    auto bytes = io::cast_bytes_mut(_buf.as_mut_slice());
    return r.read_exact(bytes);
  }

  auto write_to(auto& w) -> io::Result<> {
    auto bytes = io::cast_bytes(_buf.as_slice());
    return w.write_all(bytes);
  }
};

template <class T>
auto save_npy(Str path, Slice<const u32> shape, Slice<const T> buf) -> io::Result<>;

template <class T, u32 N>
auto save(Str path, const NdArray<T, N>& array) -> io::Result<> {
  return save_npy(path, array.shape(), array.as_slice());
}

template <class T, u32 N>
auto empty(const u32 (&shape)[N]) -> NdArray<T, N> {
  return NdArray<T, N>::new_(shape);
}

template <class T, u32 N>
auto empty_like(const NdArray<T, N>& array) -> NdArray<T, N> {
  const auto& shape = array->_shape;
  return NdArray<T, N>::new_(shape);
}

template <class T, u32 N>
auto zero(const u32 (&shape)[N]) -> NdArray<T, N> {
  return NdArray<T, N>::new_zeroed(shape);
}

template <class T, u32 N>
auto zero_like(const NdArray<T, N>& array) -> NdArray<T, N> {
  const auto& shape = array->_shape;
  return NdArray<T, N>::new_zeroed(shape);
}

}  // namespace sfc::math
