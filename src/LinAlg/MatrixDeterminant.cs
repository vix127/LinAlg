using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace LinAlg;

internal static class MatrixDeterminant
{
    /// <summary>
    /// Calculates the determinant of a 2 x 2 matrix stored in row-major order.
    /// </summary>
    /// <typeparam name="T">The numeric element type.</typeparam>
    /// <param name="values">The matrix elements in row-major order. Must contain at least four elements.</param>
    /// <returns>The determinant of the 2 x 2 matrix.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Determinant2x2<T>(ReadOnlySpan<T> values) where T : INumberBase<T>
    {
        ref readonly T readOnlyValue = ref MemoryMarshal.GetReference(values);
        ref T value = ref Unsafe.AsRef(in readOnlyValue);

        return value * Unsafe.Add(ref value, 3) - Unsafe.Add(ref value, 1) * Unsafe.Add(ref value, 2);
    }

    /// <summary>
    /// Calculates the determinant of a 3 x 3 matrix stored in row-major order.
    /// </summary>
    /// <typeparam name="T">The numeric element type.</typeparam>
    /// <param name="values">The matrix elements in row-major order. Must contain at least nine elements.</param>
    /// <returns>The determinant of the 3 x 3 matrix.</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T Determinant3x3<T>(ReadOnlySpan<T> values) where T : INumberBase<T>
    {
        ref readonly T readOnlyValue = ref MemoryMarshal.GetReference(values);
        ref T value = ref Unsafe.AsRef(in readOnlyValue);

        T a = value;
        T b = Unsafe.Add(ref value, 1);
        T c = Unsafe.Add(ref value, 2);
        T d = Unsafe.Add(ref value, 3);
        T e = Unsafe.Add(ref value, 4);
        T f = Unsafe.Add(ref value, 5);
        T g = Unsafe.Add(ref value, 6);
        T h = Unsafe.Add(ref value, 7);
        T i = Unsafe.Add(ref value, 8);

        return a * (e * i - f * h)
             - b * (d * i - f * g)
             + c * (d * h - e * g);
    }
}
