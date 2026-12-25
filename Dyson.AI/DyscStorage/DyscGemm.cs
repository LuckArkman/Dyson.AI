using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
using System.Threading.Tasks;

namespace Galileu.Node.DyscStorage;

/// <summary>
/// GEMM do prefill: Y[batch, out] = W[out, in] · X[batch, in].
/// Cada linha de W (mmap linear) é convertida uma vez e aplicada a 4 tokens,
/// para a soma das camadas caber em <see cref="PrefillBudgetMs"/>.
/// </summary>
internal static unsafe class DyscGemm
{
    /// <summary>Teto duro: soma do prefill de todas as camadas.</summary>
    public const int PrefillBudgetMs = 30_000;

    public static void MatMul(
        DyscDataType dataType, byte* w, float scale,
        float* x, float* y,
        int outDim, int inDim, int batch,
        int outRowOffset, int rows,
        ParallelOptions po)
    {
        if (batch <= 0 || rows <= 0 || inDim <= 0) return;

        switch (dataType)
        {
            case DyscDataType.BFloat16:
                MatMulBf16((ushort*)w, x, y, outDim, inDim, batch, outRowOffset, rows, po);
                break;
            case DyscDataType.Float32:
                MatMulF32((float*)w, x, y, outDim, inDim, batch, outRowOffset, rows, po);
                break;
            case DyscDataType.Int8:
                MatMulInt8(w, scale, x, y, outDim, inDim, batch, outRowOffset, rows, po);
                break;
            default:
                throw new NotSupportedException($"GEMM não suporta {dataType}");
        }
    }

    private static void ForRows(int rows, ParallelOptions po, Action<int, int> body)
    {
        int dop = Math.Max(1, po.MaxDegreeOfParallelism);
        if (rows < 32 || dop == 1)
        {
            body(0, rows);
            return;
        }

        int grain = Math.Max(8, (rows + dop * 4 - 1) / (dop * 4));
        int chunks = (rows + grain - 1) / grain;
        Parallel.For(0, chunks, po, c =>
        {
            int r0 = c * grain;
            int r1 = Math.Min(rows, r0 + grain);
            body(r0, r1);
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Bf16ToF32(ushort u)
        => BitConverter.UInt32BitsToSingle((uint)u << 16);

    // ─── BF16 ────────────────────────────────────────────────────────────────

    private static void MatMulBf16(
        ushort* w, float* x, float* y,
        int outDim, int inDim, int batch,
        int outRowOffset, int rows,
        ParallelOptions po)
    {
        if (AdvSimd.IsSupported)
        {
            ForRows(rows, po, (r0, r1) =>
            {
                for (int r = r0; r < r1; r++)
                    RowBf16Arm(w + (long)r * inDim, x, y, outDim, inDim, batch, outRowOffset + r);
            });
            return;
        }

        if (Avx2.IsSupported)
        {
            ForRows(rows, po, (r0, r1) =>
            {
                for (int r = r0; r < r1; r++)
                    RowBf16Avx(w + (long)r * inDim, x, y, outDim, inDim, batch, outRowOffset + r);
            });
            return;
        }

        ForRows(rows, po, (r0, r1) =>
        {
            for (int r = r0; r < r1; r++)
                RowBf16Soft(w + (long)r * inDim, x, y, outDim, inDim, batch, outRowOffset + r);
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RowBf16Arm(ushort* wr, float* x, float* y, int outDim, int inDim, int batch, int o)
    {
        int b = 0;
        for (; b <= batch - 4; b += 4)
            Dot4Bf16Arm(wr, x + (long)b * inDim, inDim, y, outDim, o, b);
        for (; b < batch; b++)
            y[(long)b * outDim + o] = Dot1Bf16Arm(wr, x + (long)b * inDim, inDim);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Load8Bf16Arm(ushort* p, out Vector128<float> lo, out Vector128<float> hi)
    {
        Vector128<ushort> v = AdvSimd.LoadVector128(p);
        Vector128<uint> zLo = AdvSimd.ZeroExtendWideningLower(v.GetLower());
        Vector128<uint> zHi = AdvSimd.ZeroExtendWideningUpper(v);
        lo = AdvSimd.ShiftLeftLogical(zLo, 16).AsSingle();
        hi = AdvSimd.ShiftLeftLogical(zHi, 16).AsSingle();
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Dot4Bf16Arm(ushort* w, float* x0, int inDim, float* y, int outDim, int o, int b)
    {
        float* x1 = x0 + inDim;
        float* x2 = x0 + 2 * inDim;
        float* x3 = x0 + 3 * inDim;

        Vector128<float> a0l = Vector128<float>.Zero, a0h = Vector128<float>.Zero;
        Vector128<float> a1l = Vector128<float>.Zero, a1h = Vector128<float>.Zero;
        Vector128<float> a2l = Vector128<float>.Zero, a2h = Vector128<float>.Zero;
        Vector128<float> a3l = Vector128<float>.Zero, a3h = Vector128<float>.Zero;

        int k = 0;
        int n8 = inDim & ~7;
        for (; k < n8; k += 8)
        {
            Load8Bf16Arm(w + k, out Vector128<float> wl, out Vector128<float> wh);
            a0l = AdvSimd.FusedMultiplyAdd(a0l, wl, AdvSimd.LoadVector128(x0 + k));
            a0h = AdvSimd.FusedMultiplyAdd(a0h, wh, AdvSimd.LoadVector128(x0 + k + 4));
            a1l = AdvSimd.FusedMultiplyAdd(a1l, wl, AdvSimd.LoadVector128(x1 + k));
            a1h = AdvSimd.FusedMultiplyAdd(a1h, wh, AdvSimd.LoadVector128(x1 + k + 4));
            a2l = AdvSimd.FusedMultiplyAdd(a2l, wl, AdvSimd.LoadVector128(x2 + k));
            a2h = AdvSimd.FusedMultiplyAdd(a2h, wh, AdvSimd.LoadVector128(x2 + k + 4));
            a3l = AdvSimd.FusedMultiplyAdd(a3l, wl, AdvSimd.LoadVector128(x3 + k));
            a3h = AdvSimd.FusedMultiplyAdd(a3h, wh, AdvSimd.LoadVector128(x3 + k + 4));
        }

        float s0 = Vector128.Sum(AdvSimd.Add(a0l, a0h));
        float s1 = Vector128.Sum(AdvSimd.Add(a1l, a1h));
        float s2 = Vector128.Sum(AdvSimd.Add(a2l, a2h));
        float s3 = Vector128.Sum(AdvSimd.Add(a3l, a3h));

        for (; k < inDim; k++)
        {
            float wv = Bf16ToF32(w[k]);
            s0 += wv * x0[k];
            s1 += wv * x1[k];
            s2 += wv * x2[k];
            s3 += wv * x3[k];
        }

        y[(long)b * outDim + o] = s0;
        y[(long)(b + 1) * outDim + o] = s1;
        y[(long)(b + 2) * outDim + o] = s2;
        y[(long)(b + 3) * outDim + o] = s3;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float Dot1Bf16Arm(ushort* w, float* x, int inDim)
    {
        Vector128<float> al = Vector128<float>.Zero, ah = Vector128<float>.Zero;
        int k = 0;
        int n8 = inDim & ~7;
        for (; k < n8; k += 8)
        {
            Load8Bf16Arm(w + k, out Vector128<float> wl, out Vector128<float> wh);
            al = AdvSimd.FusedMultiplyAdd(al, wl, AdvSimd.LoadVector128(x + k));
            ah = AdvSimd.FusedMultiplyAdd(ah, wh, AdvSimd.LoadVector128(x + k + 4));
        }
        float s = Vector128.Sum(AdvSimd.Add(al, ah));
        for (; k < inDim; k++)
            s += Bf16ToF32(w[k]) * x[k];
        return s;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RowBf16Avx(ushort* wr, float* x, float* y, int outDim, int inDim, int batch, int o)
    {
        int b = 0;
        for (; b <= batch - 4; b += 4)
            Dot4Bf16Avx(wr, x + (long)b * inDim, inDim, y, outDim, o, b);
        for (; b < batch; b++)
            y[(long)b * outDim + o] = Dot1Bf16Avx(wr, x + (long)b * inDim, inDim);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Load8Bf16Avx(ushort* p)
    {
        Vector128<ushort> bf = Vector128.Load(p);
        Vector256<uint> u32 = Avx2.ConvertToVector256Int32(bf).AsUInt32();
        return Avx2.ShiftLeftLogical(u32, 16).AsSingle();
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Dot4Bf16Avx(ushort* w, float* x0, int inDim, float* y, int outDim, int o, int b)
    {
        float* x1 = x0 + inDim;
        float* x2 = x0 + 2 * inDim;
        float* x3 = x0 + 3 * inDim;

        Vector256<float> a0 = Vector256<float>.Zero;
        Vector256<float> a1 = Vector256<float>.Zero;
        Vector256<float> a2 = Vector256<float>.Zero;
        Vector256<float> a3 = Vector256<float>.Zero;

        int k = 0;
        int n8 = inDim & ~7;
        if (Fma.IsSupported)
        {
            for (; k < n8; k += 8)
            {
                Vector256<float> wv = Load8Bf16Avx(w + k);
                a0 = Fma.MultiplyAdd(wv, Avx.LoadVector256(x0 + k), a0);
                a1 = Fma.MultiplyAdd(wv, Avx.LoadVector256(x1 + k), a1);
                a2 = Fma.MultiplyAdd(wv, Avx.LoadVector256(x2 + k), a2);
                a3 = Fma.MultiplyAdd(wv, Avx.LoadVector256(x3 + k), a3);
            }
        }
        else
        {
            for (; k < n8; k += 8)
            {
                Vector256<float> wv = Load8Bf16Avx(w + k);
                a0 = Avx.Add(a0, Avx.Multiply(wv, Avx.LoadVector256(x0 + k)));
                a1 = Avx.Add(a1, Avx.Multiply(wv, Avx.LoadVector256(x1 + k)));
                a2 = Avx.Add(a2, Avx.Multiply(wv, Avx.LoadVector256(x2 + k)));
                a3 = Avx.Add(a3, Avx.Multiply(wv, Avx.LoadVector256(x3 + k)));
            }
        }

        float s0 = Vector256.Sum(a0);
        float s1 = Vector256.Sum(a1);
        float s2 = Vector256.Sum(a2);
        float s3 = Vector256.Sum(a3);
        for (; k < inDim; k++)
        {
            float wv = Bf16ToF32(w[k]);
            s0 += wv * x0[k];
            s1 += wv * x1[k];
            s2 += wv * x2[k];
            s3 += wv * x3[k];
        }

        y[(long)b * outDim + o] = s0;
        y[(long)(b + 1) * outDim + o] = s1;
        y[(long)(b + 2) * outDim + o] = s2;
        y[(long)(b + 3) * outDim + o] = s3;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float Dot1Bf16Avx(ushort* w, float* x, int inDim)
    {
        Vector256<float> acc = Vector256<float>.Zero;
        int k = 0;
        int n8 = inDim & ~7;
        if (Fma.IsSupported)
        {
            for (; k < n8; k += 8)
                acc = Fma.MultiplyAdd(Load8Bf16Avx(w + k), Avx.LoadVector256(x + k), acc);
        }
        else
        {
            for (; k < n8; k += 8)
                acc = Avx.Add(acc, Avx.Multiply(Load8Bf16Avx(w + k), Avx.LoadVector256(x + k)));
        }
        float s = Vector256.Sum(acc);
        for (; k < inDim; k++)
            s += Bf16ToF32(w[k]) * x[k];
        return s;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RowBf16Soft(ushort* wr, float* x, float* y, int outDim, int inDim, int batch, int o)
    {
        int b = 0;
        for (; b <= batch - 4; b += 4)
        {
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            float* x0 = x + (long)b * inDim;
            float* x1 = x0 + inDim;
            float* x2 = x0 + 2 * inDim;
            float* x3 = x0 + 3 * inDim;
            int i = 0;
            if (Vector.IsHardwareAccelerated)
            {
                int vLen = Vector<ushort>.Count;
                int fLen = Vector<float>.Count;
                var a0 = Vector<float>.Zero;
                var a1 = Vector<float>.Zero;
                var a2 = Vector<float>.Zero;
                var a3 = Vector<float>.Zero;
                var b0 = Vector<float>.Zero;
                var b1 = Vector<float>.Zero;
                var b2 = Vector<float>.Zero;
                var b3 = Vector<float>.Zero;
                for (; i <= inDim - vLen; i += vLen)
                {
                    var vu = Unsafe.ReadUnaligned<Vector<ushort>>(wr + i);
                    Vector.Widen(vu, out var u1, out var u2);
                    u1 = Vector.ShiftLeft(u1, 16);
                    u2 = Vector.ShiftLeft(u2, 16);
                    var w1 = Vector.AsVectorSingle(u1);
                    var w2 = Vector.AsVectorSingle(u2);
                    a0 += w1 * Unsafe.ReadUnaligned<Vector<float>>(x0 + i);
                    b0 += w2 * Unsafe.ReadUnaligned<Vector<float>>(x0 + i + fLen);
                    a1 += w1 * Unsafe.ReadUnaligned<Vector<float>>(x1 + i);
                    b1 += w2 * Unsafe.ReadUnaligned<Vector<float>>(x1 + i + fLen);
                    a2 += w1 * Unsafe.ReadUnaligned<Vector<float>>(x2 + i);
                    b2 += w2 * Unsafe.ReadUnaligned<Vector<float>>(x2 + i + fLen);
                    a3 += w1 * Unsafe.ReadUnaligned<Vector<float>>(x3 + i);
                    b3 += w2 * Unsafe.ReadUnaligned<Vector<float>>(x3 + i + fLen);
                }
                s0 = Vector.Sum(a0) + Vector.Sum(b0);
                s1 = Vector.Sum(a1) + Vector.Sum(b1);
                s2 = Vector.Sum(a2) + Vector.Sum(b2);
                s3 = Vector.Sum(a3) + Vector.Sum(b3);
            }
            for (; i < inDim; i++)
            {
                float wv = Bf16ToF32(wr[i]);
                s0 += wv * x0[i];
                s1 += wv * x1[i];
                s2 += wv * x2[i];
                s3 += wv * x3[i];
            }
            y[(long)b * outDim + o] = s0;
            y[(long)(b + 1) * outDim + o] = s1;
            y[(long)(b + 2) * outDim + o] = s2;
            y[(long)(b + 3) * outDim + o] = s3;
        }
        for (; b < batch; b++)
        {
            float* xb = x + (long)b * inDim;
            float s = 0;
            int i = 0;
            if (Vector.IsHardwareAccelerated)
            {
                int vLen = Vector<ushort>.Count;
                int fLen = Vector<float>.Count;
                var acc1 = Vector<float>.Zero;
                var acc2 = Vector<float>.Zero;
                for (; i <= inDim - vLen; i += vLen)
                {
                    var vu = Unsafe.ReadUnaligned<Vector<ushort>>(wr + i);
                    Vector.Widen(vu, out var u1, out var u2);
                    u1 = Vector.ShiftLeft(u1, 16);
                    u2 = Vector.ShiftLeft(u2, 16);
                    acc1 += Vector.AsVectorSingle(u1) * Unsafe.ReadUnaligned<Vector<float>>(xb + i);
                    acc2 += Vector.AsVectorSingle(u2) * Unsafe.ReadUnaligned<Vector<float>>(xb + i + fLen);
                }
                s = Vector.Sum(acc1) + Vector.Sum(acc2);
            }
            for (; i < inDim; i++)
                s += Bf16ToF32(wr[i]) * xb[i];
            y[(long)b * outDim + o] = s;
        }
    }

    // ─── F32 ─────────────────────────────────────────────────────────────────

    private static void MatMulF32(
        float* w, float* x, float* y,
        int outDim, int inDim, int batch,
        int outRowOffset, int rows,
        ParallelOptions po)
    {
        ForRows(rows, po, (r0, r1) =>
        {
            for (int r = r0; r < r1; r++)
            {
                float* wr = w + (long)r * inDim;
                int o = outRowOffset + r;
                int b = 0;
                for (; b <= batch - 4; b += 4)
                    Dot4F32(wr, x + (long)b * inDim, inDim, y, outDim, o, b);
                for (; b < batch; b++)
                    y[(long)b * outDim + o] = Dot1F32(wr, x + (long)b * inDim, inDim);
            }
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Dot4F32(float* w, float* x0, int inDim, float* y, int outDim, int o, int b)
    {
        float* x1 = x0 + inDim;
        float* x2 = x0 + 2 * inDim;
        float* x3 = x0 + 3 * inDim;

        if (AdvSimd.IsSupported)
        {
            Vector128<float> a0 = Vector128<float>.Zero, a1 = Vector128<float>.Zero;
            Vector128<float> a2 = Vector128<float>.Zero, a3 = Vector128<float>.Zero;
            int k = 0, n4 = inDim & ~3;
            for (; k < n4; k += 4)
            {
                Vector128<float> wv = AdvSimd.LoadVector128(w + k);
                a0 = AdvSimd.FusedMultiplyAdd(a0, wv, AdvSimd.LoadVector128(x0 + k));
                a1 = AdvSimd.FusedMultiplyAdd(a1, wv, AdvSimd.LoadVector128(x1 + k));
                a2 = AdvSimd.FusedMultiplyAdd(a2, wv, AdvSimd.LoadVector128(x2 + k));
                a3 = AdvSimd.FusedMultiplyAdd(a3, wv, AdvSimd.LoadVector128(x3 + k));
            }
            float s0 = Vector128.Sum(a0), s1 = Vector128.Sum(a1);
            float s2 = Vector128.Sum(a2), s3 = Vector128.Sum(a3);
            for (; k < inDim; k++)
            {
                float wv = w[k];
                s0 += wv * x0[k]; s1 += wv * x1[k];
                s2 += wv * x2[k]; s3 += wv * x3[k];
            }
            y[(long)b * outDim + o] = s0;
            y[(long)(b + 1) * outDim + o] = s1;
            y[(long)(b + 2) * outDim + o] = s2;
            y[(long)(b + 3) * outDim + o] = s3;
            return;
        }

        if (Avx.IsSupported)
        {
            Vector256<float> a0 = Vector256<float>.Zero, a1 = Vector256<float>.Zero;
            Vector256<float> a2 = Vector256<float>.Zero, a3 = Vector256<float>.Zero;
            int k = 0, n8 = inDim & ~7;
            if (Fma.IsSupported)
            {
                for (; k < n8; k += 8)
                {
                    Vector256<float> wv = Avx.LoadVector256(w + k);
                    a0 = Fma.MultiplyAdd(wv, Avx.LoadVector256(x0 + k), a0);
                    a1 = Fma.MultiplyAdd(wv, Avx.LoadVector256(x1 + k), a1);
                    a2 = Fma.MultiplyAdd(wv, Avx.LoadVector256(x2 + k), a2);
                    a3 = Fma.MultiplyAdd(wv, Avx.LoadVector256(x3 + k), a3);
                }
            }
            else
            {
                for (; k < n8; k += 8)
                {
                    Vector256<float> wv = Avx.LoadVector256(w + k);
                    a0 = Avx.Add(a0, Avx.Multiply(wv, Avx.LoadVector256(x0 + k)));
                    a1 = Avx.Add(a1, Avx.Multiply(wv, Avx.LoadVector256(x1 + k)));
                    a2 = Avx.Add(a2, Avx.Multiply(wv, Avx.LoadVector256(x2 + k)));
                    a3 = Avx.Add(a3, Avx.Multiply(wv, Avx.LoadVector256(x3 + k)));
                }
            }
            float s0 = Vector256.Sum(a0), s1 = Vector256.Sum(a1);
            float s2 = Vector256.Sum(a2), s3 = Vector256.Sum(a3);
            for (; k < inDim; k++)
            {
                float wv = w[k];
                s0 += wv * x0[k]; s1 += wv * x1[k];
                s2 += wv * x2[k]; s3 += wv * x3[k];
            }
            y[(long)b * outDim + o] = s0;
            y[(long)(b + 1) * outDim + o] = s1;
            y[(long)(b + 2) * outDim + o] = s2;
            y[(long)(b + 3) * outDim + o] = s3;
            return;
        }

        float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        for (int k = 0; k < inDim; k++)
        {
            float wv = w[k];
            t0 += wv * x0[k]; t1 += wv * x1[k];
            t2 += wv * x2[k]; t3 += wv * x3[k];
        }
        y[(long)b * outDim + o] = t0;
        y[(long)(b + 1) * outDim + o] = t1;
        y[(long)(b + 2) * outDim + o] = t2;
        y[(long)(b + 3) * outDim + o] = t3;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float Dot1F32(float* w, float* x, int n)
    {
        if (AdvSimd.IsSupported)
        {
            Vector128<float> acc = Vector128<float>.Zero;
            int k = 0, n4 = n & ~3;
            for (; k < n4; k += 4)
                acc = AdvSimd.FusedMultiplyAdd(acc, AdvSimd.LoadVector128(w + k), AdvSimd.LoadVector128(x + k));
            float s = Vector128.Sum(acc);
            for (; k < n; k++) s += w[k] * x[k];
            return s;
        }
        if (Avx.IsSupported)
        {
            Vector256<float> acc = Vector256<float>.Zero;
            int k = 0, n8 = n & ~7;
            if (Fma.IsSupported)
            {
                for (; k < n8; k += 8)
                    acc = Fma.MultiplyAdd(Avx.LoadVector256(w + k), Avx.LoadVector256(x + k), acc);
            }
            else
            {
                for (; k < n8; k += 8)
                    acc = Avx.Add(acc, Avx.Multiply(Avx.LoadVector256(w + k), Avx.LoadVector256(x + k)));
            }
            float s = Vector256.Sum(acc);
            for (; k < n; k++) s += w[k] * x[k];
            return s;
        }
        float sum = 0;
        for (int k = 0; k < n; k++) sum += w[k] * x[k];
        return sum;
    }

    // ─── Int8 ────────────────────────────────────────────────────────────────

    private static void MatMulInt8(
        byte* w, float scale, float* x, float* y,
        int outDim, int inDim, int batch,
        int outRowOffset, int rows,
        ParallelOptions po)
    {
        ForRows(rows, po, (r0, r1) =>
        {
            for (int r = r0; r < r1; r++)
            {
                sbyte* wr = (sbyte*)(w + (long)r * inDim);
                int o = outRowOffset + r;
                for (int b = 0; b < batch; b++)
                {
                    float* xb = x + (long)b * inDim;
                    float s = 0;
                    for (int k = 0; k < inDim; k++)
                        s += wr[k] * xb[k];
                    y[(long)b * outDim + o] = s * scale;
                }
            }
        });
    }
}
