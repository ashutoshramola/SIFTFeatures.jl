using Test, Aqua, SIFTFeatures, LinearAlgebra
import Random
using ColorTypes: Gray, RGB, RGBA
using FixedPointNumbers: N0f8
const SF = SIFTFeatures
include("fixtures.jl")

@testset "Aqua.jl package quality" begin
    Aqua.test_all(SIFTFeatures)
end

struct _ZeroBasedArray{T,N,A<:AbstractArray{T,N}} <: AbstractArray{T,N}
    data::A
end
Base.size(a::_ZeroBasedArray) = size(a.data)
Base.axes(a::_ZeroBasedArray) = map(n -> 0:(n - 1), size(a.data))
Base.getindex(a::_ZeroBasedArray, I::Int...) = a.data[(i + 1 for i in I)...]

@noinline function test_inputs()
    for a in (zeros(Float32,0,0),zeros(Float32,0,12),zeros(Float32,1,1),
              fill(0.5f0,32,40),zeros(UInt8,32,40),trues(32,40))
        k,d = sift(a)
        @test isempty(k)
        @test size(d) == (128,0)
        @test eltype(d) == Float32
    end
    a = fixture(80,96)
    for sym in (:validate, :grayscale_float, :double_image, :gaussian_blur, :gaussian_blur!,
                :default_octaves, :is_extremum, :derivatives, :localize,
                :orientations, :orientations!, :descriptor, :descriptor!, :angle32,
                :OrientationWorkspace, :DescriptorWorkspace)
        @test Base.ispublic(SIFTFeatures, sym)
    end
    @test SF.grayscale_float(Gray.(a)) == a
    @test SF.grayscale_float(RGB.(a,a,a)) ≈ a
    @test SF.grayscale_float(RGBA.(a,a,a,0.2f0)) ≈ a
    u = UInt8.(round.(a.*255))
    @test SF.grayscale_float(u) ≈ Float32.(u)./255
    u16 = round.(UInt16, Float64.(a).*typemax(UInt16))
    @test SF.grayscale_float(u16) ≈ Float32.(Float64.(u16)./typemax(UInt16))
    u32 = round.(UInt32, Float64.(a).*typemax(UInt32))
    @test SF.grayscale_float(u32) ≈ Float32.(Float64.(u32)./typemax(UInt32))
    u64 = UInt64[0 typemax(UInt64)÷2 typemax(UInt64); 1 2 3]
    @test SF.grayscale_float(u64)[1, :] ≈ Float32[0.0, 0.5, 1.0]
    @test SF.grayscale_float(Gray{N0f8}.(a)) ≈ Float32.(Gray{N0f8}.(a))
    large = fill(0.25f0, 260, 260)
    @test SF.grayscale_float(large) == large
    for v in (NaN32, Inf32, -0.1f0, 1.1f0)
        bad_large = copy(large)
        bad_large[end, end] = v
        @test_throws ArgumentError SF.grayscale_float(bad_large)
    end
    @test sift(@view a[:,:]) == sift(a)
    @test sift(transpose(a)) == sift(permutedims(a))
    for v in (NaN,Inf,-0.1,1.1)
        @test_throws ArgumentError sift(fill(v,20,20))
    end
    for c in (SIFTConfig(sigma=0),SIFTConfig(sigma=0.8),SIFTConfig(first_octave=1),
              SIFTConfig(nfeatures=-1),SIFTConfig(octave_layers=0),
              SIFTConfig(contrast_threshold=-1),SIFTConfig(edge_threshold=0),
              SIFTConfig(assumed_input_sigma=NaN),SIFTConfig(sigma=Inf))
        @test_throws ArgumentError sift(a;config=c)
    end
    @test_throws ArgumentError sift(a;octaves=-1)
    @test_throws ArgumentError sift(a;octaves=100)
    @test_throws ArgumentError sift(a;octaves=true)
    @test_throws ArgumentError sift(a;octaves=false)
    @test_throws ArgumentError gaussian_pyramid(a;octaves=true)
    @test_throws ArgumentError gaussian_pyramid(a;octaves=false)
    @test size(last(sift(a;octaves=0))) == (128,0)
    # The final octave may be two pixels wide, but cannot have a singleton axis.
    for first_octave in (-1,0), dims in ((2,2),(2,9),(3,3),(9,2))
        tiny = ones(Float32,dims)
        c = SIFTConfig(;first_octave)
        allowed = first_octave == -1 ? 2 : 1
        @test length(gaussian_pyramid(tiny,c;octaves=allowed)) == allowed
        @test_throws ArgumentError gaussian_pyramid(tiny,c;octaves=allowed+1)
        @test_throws ArgumentError sift(tiny;config=c,octaves=allowed+1)
    end
    @test_throws ArgumentError gaussian_pyramid(ones(Float32,1,20),SIFTConfig(first_octave=0);octaves=1)
end

@testset "Inputs and parameters" begin
    test_inputs()
end

@noinline function test_descriptor()
    center = 17
    horizontal = Float32[x/64 for y in 1:33,x in 1:33]
    vertical = permutedims(horizontal)
    dh = SF.descriptor(horizontal,center,center,1/3,0)
    dv = SF.descriptor(vertical,center,center,1/3,0)
    # Positive x is bin 0; positive image y is upward-gradient bin 6.
    @test findall(>(0),dh) == collect(1:8:128)
    # Float32 atan can leak roundoff-sized mass into the neighboring axis bin.
    @test findall(>(2e-6),dv) == collect(7:8:128)
    # Rotating the frame 90 degrees puts the vertical gradient in bin 0.
    @test SF.descriptor(vertical,center,center,1/3,pi/2) ≈ dh atol=2e-6
    # A 22.5-degree upward gradient lies halfway between bins 0 and 1.
    diagonal = Float32[0.5+(x-tan(pi/8)*y)/128 for y in 1:33,x in 1:33]
    dd = SF.descriptor(diagonal,center,center,1/3,0)
    @test findall(>(0),dd) == sort(vcat(collect(1:8:128),collect(2:8:128)))
    @test all(isapprox.(dd[1:8:128],dd[2:8:128];atol=2e-6))
    # One impulse at (row=-2,col=+1) has three in-window gradients:
    # (+x at -2,0), (-x at -2,2), and (+upward-y at -1,1).
    # At width=1, half-cell interpolation produces these seven independent
    # row/column/orientation addresses. All seven exceed the 0.2 clip before
    # the final normalization, so their expected values are 1/sqrt(7).
    impulse = zeros(Float32,33,33)
    impulse[center-2,center+1] = 1
    expected = zeros(Float32,128)
    expected[[9,17,19,27,29,51,59]] .= Float32(1/sqrt(7))
    actual = SF.descriptor(impulse,center,center,1/3,0)
    @test actual ≈ expected atol=2e-6
    @test !isapprox(reverse(actual),expected;atol=2e-6)
    out_buf = fill(-1f0, 128)
    hist_buf = fill(-1.0, 128)
    @test SF.descriptor!(out_buf, hist_buf, impulse, center, center, 1/3, 0) === out_buf
    @test out_buf == actual
    @test hist_buf == Float64.(out_buf)
    @test SF.descriptor!(out_buf, hist_buf, zeros(Float32, 33, 33), center, center, 1/3, 0) == zeros(Float32, 128)
    @test_throws DimensionMismatch SF.descriptor!(zeros(Float32, 127), hist_buf, impulse, center, center, 1/3, 0)
    @test_throws DimensionMismatch SF.descriptor!(out_buf, zeros(Float64, 127), impulse, center, center, 1/3, 0)
    @test_throws ArgumentError SF.descriptor(impulse, center, center, 0.0, 0.0)
    @test_throws ArgumentError SF.descriptor(impulse, center, center, -1.0, 0.0)
    @test_throws ArgumentError SF.descriptor(impulse, center, center, 1.6, NaN)
    # Regression for #12: huge finite coordinates throw ArgumentError (not InexactError),
    # huge finite sigma stays bounded by image diagonal, and DescriptorWorkspace works in-place.
    @test_throws ArgumentError SF.descriptor(impulse, 1e30, center, 1.6, 0.0)
    @test_throws ArgumentError SF.descriptor(impulse, center, -1e30, 1.6, 0.0)
    d_huge_sigma = SF.descriptor(horizontal, center, center, 1e30, 0.0)
    @test all(isfinite, d_huge_sigma) && abs(norm(d_huge_sigma) - 1f0) < 2f-6
    desc_ws = SF.DescriptorWorkspace(64)
    @test SF.descriptor!(out_buf, desc_ws, impulse, center, center, 1/3, 0) === out_buf
    @test out_buf == actual
    @test_throws DimensionMismatch SF.descriptor!(zeros(Float32, 127), desc_ws, impulse, center, center, 1/3, 0)
    # Sweep angles and scales to exercise Float32/Float64 window boundary clipping,
    # including the exact half-ULP boundary where Float64 v < 2.5 rounds to Float32 2.5f0 (rb == 4.0f0).
    sigma_edge = 5.0 / (3.0 * (2.5 - 5e-8))
    d_edge = SF.descriptor!(out_buf, hist_buf, horizontal, center, center, sigma_edge, 0.0)
    @test all(isfinite, d_edge) && abs(norm(d_edge) - 1f0) < 2f-6
    for sigma in (1.2, 1.6, 2.7, 4.1), ang in range(0.0, 2pi; length=73)
        d_ang = SF.descriptor!(out_buf, hist_buf, horizontal, center, center, sigma, ang)
        @test all(isfinite, d_ang) && abs(norm(d_ang) - 1f0) < 2f-6
    end
    # Regression for #11: large/negative finite angles must remain 2π-periodic and finite.
    for ang in (-floatmax(Float64), -1e40, -1e7, -1000.0, -pi/2, 2pi, 1000.0, 1e7, 1e40, floatmax(Float64))
        d_large = SF.descriptor(horizontal, center, center, 1.6, ang)
        d_red = SF.descriptor(horizontal, center, center, 1.6, rem2pi(ang, RoundDown))
        @test all(isfinite, d_large) && abs(norm(d_large) - 1f0) < 2f-6
        @test d_large == d_red
    end
    # Regression for #9: bound _exp_neg_f32 and _atan2_f32 minimax approximation errors.
    exp_xs = range(0f0, 1.5625f0; length=10_001)
    @test maximum(x -> abs(SF._exp_neg_f32(x) - exp(-Float64(x))), exp_xs) < 5e-7
    @test maximum(x -> abs(SF._exp_neg_f32(x) - exp(-Float64(x))) / exp(-Float64(x)), exp_xs) < 2.5e-6
    atan_grid = range(-1f0, 1f0; length=101)
    @test maximum(abs(SF._atan2_f32(y, x) - atan(Float64(y), Float64(x)))
                  for y in atan_grid, x in atan_grid if !(y == 0f0 && x == 0f0)) < 5e-6
    # Undersized _DescriptorWorkspace grows safely instead of writing out of bounds.
    expected_big = SF.descriptor(horizontal, center, center, 2.7, 0.4)
    for init_cap in (0, 8, 16)
        small_ws = SF._DescriptorWorkspace(init_cap)
        out_small = Vector{Float32}(undef, 128)
        SF._descriptor!(out_small, small_ws, horizontal, center, center, 2.7, 0.4)
        @test out_small == expected_big
        @test length(small_ws.rb) >= 29
        @test (@allocated SF._descriptor!(out_small, small_ws, horizontal, center, center, 2.7, 0.4)) == 0
    end
    # RootSIFT descriptor transform and integrated SIFTConfig(rootsift=true).
    r_direct = SF.descriptor(impulse, center, center, 1/3, 0; rootsift=true)
    r_post = rootsift(actual)
    @test r_direct ≈ r_post atol=2e-6
    @test abs(norm(r_direct) - 1f0) < 2f-6
    @test SF.descriptor!(out_buf, desc_ws, impulse, center, center, 1/3, 0; rootsift=true) === out_buf
    @test out_buf == r_direct
    @test (@allocated SF.descriptor!(out_buf, desc_ws, impulse, center, center, 1/3, 0; rootsift=true)) == 0
    # Zero vector stays zero; scale-invariance holds; invalid inputs throw ArgumentError.
    @test rootsift(zeros(Float32, 128)) == zeros(Float32, 128)
    @test rootsift(Float32[1, 3, 0, 0]) ≈ Float32[0.5, sqrt(0.75f0), 0, 0] atol=1e-6
    @test rootsift(Float32[10, 30, 0, 0]) ≈ rootsift(Float32[1, 3, 0, 0]) atol=1e-6
    @test rootsift(Int[1, 3, 0, 0]) ≈ Float32[0.5, sqrt(0.75f0), 0, 0] atol=1e-6
    for T in (Float16, Float32, Float64)
        tiny, huge = nextfloat(zero(T)), floatmax(T)
        bins = hcat(fill(tiny, 128), fill(huge, 128), zeros(T, 128))
        expected = fill(T(inv(sqrt(128))), 128)
        @test rootsift(bins[:, 1]) ≈ expected
        @test rootsift!(bins) === bins
        @test bins[:, 1] ≈ expected
        @test bins[:, 2] ≈ expected
        @test all(iszero, bins[:, 3])
    end
    # The bin-to-peak ratio underflows in Float64, but its square root is representable.
    smallest, largest = nextfloat(0.0), floatmax(Float64)
    @test rootsift([smallest, largest])[1] ≈ Float64(sqrt(big(smallest) / big(largest)))
    @test rootsift(fill(big(2)^1024, 4)) == fill(0.5f0, 4)
    mat_rs = Float32[1 0; 3 0; 0 2; 0 2]
    mat_rs_copy = copy(mat_rs)
    @test rootsift!(mat_rs_copy) === mat_rs_copy
    @test mat_rs_copy ≈ Float32[0.5 0; sqrt(0.75f0) 0; 0 sqrt(0.5f0); 0 sqrt(0.5f0)] atol=1e-6
    @test (@allocated rootsift!(mat_rs_copy)) == 0
    @test_throws ArgumentError rootsift(Float32[-0.1, 1.0])
    @test_throws ArgumentError rootsift(Float32[NaN32, 1.0])
    @test_throws ArgumentError rootsift(Float32[Inf32, 1.0])
    @test_throws ArgumentError rootsift!(Float32[-1.0 0.0; 1.0 1.0])
    @test_throws ArgumentError rootsift!(_ZeroBasedArray(Float32[1.0, 2.0]))
end

@testset "Independent descriptor layout and interpolation" begin
    test_descriptor()
end

@noinline function test_scale_space()
    a = reshape(Float32.(1:12)./12,3,4)
    b = SF.double_image(a)
    @test b[1:2:end,1:2:end] == a
    @test b[2,2] ≈ sum(a[1:2,1:2])/4
    @test b[end,end] == a[end,end]
    p = gaussian_pyramid(fixture(81,95);octaves=3)
    @test length(p) == 3
    @test all(length(o)==6 for o in p)
    @test size(p[1][1]) == (162,190)
    @test size(p[3][1]) == (40,47)
    @test p[2][1] == p[1][4][1:2:162,1:2:190]
    d = dog_pyramid(p)
    @test length(d[1]) == 5
    @test d[2][3] == p[2][4]-p[2][3]
    @test maximum(abs,SF.gaussian_blur(ones(Float32,20,20),1.5).-1) < 2e-6
    blur_src = fixture(32, 40)
    blur_dst = similar(blur_src)
    blur_dst2 = similar(blur_src)
    blur_tmp = similar(blur_src)
    @test SF.gaussian_blur!(blur_dst, blur_src, 1.5) === blur_dst
    @test blur_dst == SF.gaussian_blur(blur_src, 1.5)
    @test SF.gaussian_blur!(blur_dst2, blur_tmp, blur_src, 1.5) == blur_dst
    @test SF.gaussian_blur!(blur_dst, blur_src, 0.0) == blur_src
    @test SF.gaussian_blur!(blur_dst2, blur_tmp, blur_src, 0.0) == blur_src
    @test_throws ArgumentError SF.gaussian_blur!(blur_dst, blur_dst, blur_src, 1.5)
    @test_throws ArgumentError SF.gaussian_blur!(blur_dst, blur_src, blur_src, 1.5)
    # Distinct Matrix objects sharing backing storage (via reshape) must also be caught.
    shared_vec = copy(vec(blur_src))
    alias_a = reshape(shared_vec, size(blur_src))
    alias_b = reshape(shared_vec, size(blur_src))
    @test alias_a !== alias_b
    @test_throws ArgumentError SF.gaussian_blur!(alias_a, alias_b, blur_src, 1.5)
    @test_throws ArgumentError SF.gaussian_blur!(blur_dst, alias_b, alias_a, 1.5)
    @test SF.gaussian_blur!(alias_a, similar(blur_src), alias_b, 1.5) == SF.gaussian_blur(blur_src, 1.5)
    @test_throws ArgumentError SF.gaussian_blur(blur_src, -0.5)
    @test_throws ArgumentError SF.gaussian_blur(blur_src, NaN)
    @test_throws ArgumentError SF.gaussian_blur(blur_src, 1e20)
    @test_throws ArgumentError SF.gaussian_blur!(blur_dst, blur_tmp, blur_src, 1e20)
    @test_throws DimensionMismatch SF.gaussian_blur!(zeros(Float32, 10, 10), blur_src, 1.5)
    @test_throws DimensionMismatch SF.gaussian_blur!(blur_dst, zeros(Float32, 10, 10), blur_src, 1.5)
    @test_throws ArgumentError SF.gaussian_blur!(zeros(Float32, 1, 5), zeros(Float32, 1, 5), zeros(Float32, 1, 5), 1.5)
    @test_throws ArgumentError SF.gaussian_blur!(zeros(Float32, 1, 5), zeros(Float32, 1, 5), 0.0)
    # Multi-period reflect-101 when kernel radius exceeds tiny image dimensions (r = 12 > h = 2, w = 3).
    tiny_2x3 = Float32[0.2 0.5 0.8; 0.3 0.6 0.9]
    @test all(isfinite, SF.gaussian_blur(tiny_2x3, 3.0))
    # Regression for #10: r = 0 (sigma = 0.05) on h % 32 == 0 and GC.@preserve in blur kernels.
    exact32 = Float32[(x + y) / 100 for y in 1:32, x in 1:32]
    @test SF.gaussian_blur(exact32, 0.05) == exact32
    cols_ir = string(only(Base.code_lowered(SF._blur_cols!, (Matrix{Float32}, Matrix{Float32}, Memory{Float32}, Int, UnitRange{Int}))))
    rows_ir = string(only(Base.code_lowered(SF._blur_rows!, (Matrix{Float32}, Matrix{Float32}, Memory{Float32}, Int, UnitRange{Int}))))
    scan_ir = string(only(Base.code_lowered(SF._scan_octave_columns!, (Vector{SF.LocalizedCandidate}, Vector{Matrix{Float32}}, Int, Int, Int, UnitRange{Int}, Int, Float32, SIFTConfig))))
    desc_ir = string(only(Base.code_lowered(SF._descriptor!, (Vector{Float32}, SF.DescriptorWorkspace, Matrix{Float32}, Float64, Float64, Float64, Float32, Bool))))
    blas_ir = string(only(Base.code_lowered(SF._match_blas_hybrid, (Matrix{Float32}, Matrix{Float32}, Float64, Bool))))
    @test occursin("gc_preserve", cols_ir)
    @test occursin("gc_preserve", rows_ir)
    @test occursin("gc_preserve", scan_ir)
    @test occursin("gc_preserve", desc_ir)
    @test occursin("gc_preserve", blas_ir)
    # Candidate deduplication when two neighboring lattice points converge to the same extremum,
    # including large coordinates beyond 2^18 that would collide under narrow bit-packing.
    dup_cands = [
        SF.LocalizedCandidate(1, -1, 2, 10, 12, 10.1, 12.2, 1.8, 0.05),
        SF.LocalizedCandidate(1, -1, 2, 10, 12, 10.1, 12.2, 1.8, 0.05),
        SF.LocalizedCandidate(1, -1, 2, 262145, 262145, 10.1, 12.2, 1.8, 0.05),
        SF.LocalizedCandidate(1, -1, 3, 1, 1, 10.1, 12.2, 2.2, 0.06),
    ]
    @test length(SF._dedup_candidates(dup_cands)) == 3
    @test CartesianIndex(SIFTKeypoint(10.4f0, 20.6f0, 1.6f0, 0.0f0, 0.1f0, 0, 1)) == CartesianIndex(10, 21)
    # Known quadratic extremum with a non-integer x/y/scale maximum.
    dogs = [Float32[1-0.05*((x-10.2)^2+(y-9.7)^2+(l-3.15)^2)
                     for y in 1:21,x in 1:21] for l in 1:5]
    loc = SF.localize(dogs,10,10,3,SIFTConfig())
    @test loc !== nothing
    @test loc.x ≈ 10.2 atol=1e-5
    @test loc.y ≈ 9.7 atol=1e-5
    @test loc.sigma ≈ 1.6*2^((2+0.15)/3) atol=1e-5
    @test SF.is_extremum(dogs,10,10,3)
    negative = [-level for level in dogs]
    @test SF.is_extremum(negative,10,10,3)
    @test SF.localize(negative,10,10,3,SIFTConfig()).x ≈ loc.x
    @test SF.localize([level.*0.001 for level in dogs],10,10,3,SIFTConfig()) === nothing
    plateau = deepcopy(dogs)
    plateau[3][10,11] = plateau[3][10,10]
    @test !SF.is_extremum(plateau,10,10,3)
    @test SF.localize([zeros(Float32,21,21) for _ in 1:5],10,10,3,SIFTConfig()) === nothing
    edge = [Float32[1-0.001*(x-10)^2-0.5*(y-10)^2-0.1*(l-3)^2
                     for y in 1:21,x in 1:21] for l in 1:5]
    @test SF.localize(edge,10,10,3,SIFTConfig()) === nothing
    @test_throws ArgumentError SF.is_extremum(dogs, 1, 10, 3)
    @test_throws ArgumentError SF.is_extremum(dogs, 10, 10, 1)
    @test_throws ArgumentError SF.derivatives(dogs, 1, 10, 3)
    @test_throws ArgumentError SF.derivatives(dogs[1:1], 10, 10, 1)
    @test_throws ArgumentError SF.localize(dogs[1:2], 10, 10, 2, SIFTConfig())
    @test_throws ArgumentError SF.localize(dogs, 10, 10, 3, SIFTConfig(octave_layers=0))
    @test_throws DimensionMismatch SF.localize([dogs[1], zeros(Float32, 20, 21), dogs[3], dogs[4], dogs[5]], 10, 10, 3, SIFTConfig())
    # Regression for #12: public scale-space helpers reject non-1-based indexing with ArgumentError.
    zmat = _ZeroBasedArray(ones(Float32, 10, 10))
    zdogs = _ZeroBasedArray(dogs)
    @test_throws ArgumentError SF.dog_pyramid(_ZeroBasedArray([dogs]))
    @test_throws ArgumentError SF.dog_pyramid([zdogs])
    @test_throws ArgumentError SF.is_extremum(zdogs, 10, 10, 3)
    @test_throws ArgumentError SF.is_extremum([zmat, zmat, zmat], 5, 5, 2)
    @test_throws ArgumentError SF.derivatives(zdogs, 10, 10, 3)
    @test_throws ArgumentError SF.derivatives([zmat, zmat, zmat], 5, 5, 2)
    @test_throws ArgumentError SF.localize(zdogs, 10, 10, 3, SIFTConfig())
    @test_throws ArgumentError SF.localize([zmat, zmat, zmat, zmat, zmat], 5, 5, 3, SIFTConfig())
    # Analytical Gaussian blob: the DoG extremum's lower scale is s/sqrt(k).
    blob = Float32[exp(-((x-50.3)^2+(y-49.7)^2)/32) for y in 1:101,x in 1:101]
    bk,_ = sift(blob;config=SIFTConfig(assumed_input_sigma=0))
    @test !isempty(bk)
    @test all(p->hypot(p.x-50.3,p.y-49.7)<0.05,bk)
    @test all(p->abs(p.sigma/(4/2^(1/6))-1)<0.01,bk)
    @test SF.angle32(2pi-1e-9) == 0f0
    @test 0 <= SF.angle32(-1e-5) < 2pi
end

@testset "Scale space and interpolation" begin
    test_scale_space()
end

@noinline function test_detection()
    # Dimensions minus one are divisible by four: a 90-degree rotation preserves
    # the sampling phase through octave 2, isolating rotation from resampling.
    a = fixture(161,193)
    k,d = sift(a)
    @test length(k) > 30
    @test size(d) == (128,length(k))
    @test all(isfinite,d) && all(d .>= 0)
    @test all(abs.(vec(sum(abs2,d;dims=1)).-1) .< 2e-6)
    @test all(p->p.x isa Float32 && p.sigma>0 && 0<=p.angle<2pi,k)
    @test any(p->abs(p.x-round(p.x))>0.05,k)
    @test length(unique((p.x,p.y,p.sigma,p.angle) for p in k)) == length(k)
    @test issorted([p.response for p in k];rev=true)
    limited,ld = sift(a;config=SIFTConfig(nfeatures=12))
    @test limited == k[1:12]
    @test ld == d[:,1:12]
    @test length(first(sift(a;config=SIFTConfig(contrast_threshold=0.1)))) <= length(k)
    k0,d0 = sift(a;config=SIFTConfig(first_octave=0))
    @test !isempty(k0) && minimum(p.octave for p in k0)>=0
    @test size(d0,2)==length(k0)
    k_rs, d_rs = sift(a; config=SIFTConfig(rootsift=true))
    @test k_rs == k
    @test size(d_rs) == size(d)
    @test all(isfinite, d_rs) && all(d_rs .>= 0)
    @test all(abs.(vec(sum(abs2, d_rs; dims=1)) .- 1) .< 2e-6)
    @test maximum(abs.(d_rs .- rootsift(d))) < 2e-6
    kr,dr = sift(rotl90(a))
    m = match_descriptors(d,dr;crosscheck=true)
    @test length(m) >= 0.65length(k)
    errors = [hypot(kr[t.train].x-k[t.query].y,
                    kr[t.train].y-(size(a,2)+1-k[t.query].x)) for t in m]
    @test count(<(1.0),errors) >= 0.95length(m)
    good = [t for t in m if hypot(kr[t.train].x-k[t.query].y,kr[t.train].y-(size(a,2)+1-k[t.query].x))<1]
    @test all(abs(mod(kr[t.train].angle-k[t.query].angle+pi/2+pi,2pi)-pi)<0.08 for t in good)
    ks,ds = sift(SF.double_image(a))
    ms = match_descriptors(d,ds;crosscheck=true)
    @test length(ms) > 20
    @test count(t->hypot(ks[t.train].x-(2k[t.query].x-1),ks[t.train].y-(2k[t.query].y-1))<1.5,ms) > 0.85length(ms)
    # Ramps pin the orientation sign and flat windows must give finite zeros.
    ramp = Float32[x/65 for y in 1:65,x in 1:65]
    @test only(SF.orientations(ramp,33,33,2.0)) ≈ 0 atol=1e-7
    @test only(SF.orientations(permutedims(ramp),33,33,2.0)) ≈ pi/2 atol=1e-7
    ang_buf = [99.0]
    ori_hist = fill(-1.0, 36)
    ori_sm = fill(-1.0, 36)
    @test SF.orientations!(ang_buf, ori_hist, ori_sm, ramp, 33, 33, 2.0) === ang_buf
    @test ang_buf == SF.orientations(ramp, 33, 33, 2.0)
    @test isempty(SF.orientations!(ang_buf, ori_hist, ori_sm, zeros(Float32, 65, 65), 33, 33, 2.0))
    @test_throws DimensionMismatch SF.orientations!(ang_buf, zeros(Float64, 35), ori_sm, ramp, 33, 33, 2.0)
    @test_throws DimensionMismatch SF.orientations!(ang_buf, ori_hist, zeros(Float64, 35), ramp, 33, 33, 2.0)
    @test_throws ArgumentError SF.orientations(ramp, 33, 33, 0.0)
    @test_throws ArgumentError SF.orientations(ramp, 33, 33, -1.0)
    @test_throws ArgumentError SF.orientations(ramp, 33, 33, 1e20)
    ori_ws = SF.OrientationWorkspace()
    @test SF.orientations!(ang_buf, ori_ws, ramp, 33, 33, 2.0) === ang_buf
    @test ang_buf == SF.orientations(ramp, 33, 33, 2.0)
    @test_throws ArgumentError SF.orientations!(ang_buf, ori_ws, ramp, 33, 33, 1e20)
    # Small OrientationWorkspace grows safely for larger windows and stays zero-alloc on reuse.
    small_ori_ws = SF.OrientationWorkspace(1)
    @test SF.orientations!(ang_buf, small_ori_ws, ramp, 33, 33, 5.0) == SF.orientations(ramp, 33, 33, 5.0)
    @test (@allocated SF.orientations!(ang_buf, small_ori_ws, ramp, 33, 33, 5.0)) == 0
    @test SF.descriptor(zeros(Float32,30,30),15.,15.,2.,0.) == zeros(Float32,128)
    # Regression for #8: large-scale keypoints whose descriptor column slice exceeds
    # 256 rows must not overflow _DescriptorWorkspace even when levels[1] is released early.
    large_blob0 = Float32[exp(-((x - 160.3)^2 + (y - 160.7)^2) / (2 * 24.0^2)) for y in 1:320, x in 1:320]
    kl0, dl0 = sift(large_blob0; config=SIFTConfig(sigma=12.0, first_octave=0, assumed_input_sigma=0.0), octaves=1)
    @test !isempty(kl0)
    @test size(dl0) == (128, length(kl0))
    @test all(isfinite, dl0) && all(abs.(vec(sum(abs2, dl0; dims=1)) .- 1) .< 2e-6)
    @test all(p -> hypot(p.x - 160.3, p.y - 160.7) < 0.25, kl0)
    large_blob_m1 = Float32[exp(-((x - 100.3)^2 + (y - 100.7)^2) / (2 * 14.0^2)) for y in 1:200, x in 1:200]
    klm, dlm = sift(large_blob_m1; config=SIFTConfig(sigma=12.0, first_octave=-1, assumed_input_sigma=0.0), octaves=1)
    @test !isempty(klm)
    @test size(dlm) == (128, length(klm))
    @test all(isfinite, dlm) && all(abs.(vec(sum(abs2, dlm; dims=1)) .- 1) .< 2e-6)
    @test all(p -> hypot(p.x - 100.3, p.y - 100.7) < 0.25, klm)
end

@testset "Detection, descriptors, and geometric consistency" begin
    test_detection()
end

@noinline function test_matching()
    a = zeros(Float32,128,2); a[1,2] = 1
    b = zeros(Float32,128,3); b[1,:] = [0.1,0.3,1.1]
    m = match_descriptors(a,b)
    @test [(t.query,t.train) for t in m] == [(1,1),(2,3)]
    @test [t.distance for t in m] ≈ [0.1,0.1]
    # Ratio applies to distances, not squared distances (0.7/1 fails at 0.6).
    @test isempty(match_descriptors(zeros(128,1),hcat(fill(0.7,128),ones(128));ratio=0.6))
    @test isempty(match_descriptors(a,zeros(128,2)))
    @test isempty(match_descriptors(a,b[:,1:1]))
    @test isempty(match_descriptors(zeros(128,0),b))
    many = hcat(a[:,1],a[:,1].+0.001,a[:,2])
    @test [(t.query,t.train) for t in match_descriptors(many,b;crosscheck=true)] == [(2,1),(3,3)]
    exact = zeros(Float32,128,1)
    distinct = hcat(exact,ones(Float32,128,1))
    @test [(t.query,t.train) for t in match_descriptors(exact,distinct;ratio=1e-200)] == [(1,1)]
    @test isempty(match_descriptors(exact,hcat(exact,exact);ratio=1e-200))
    # Large descriptor matrices (na * nb >= 4096) exercise the chunked matcher path.
    big_q = zeros(Float32, 128, 70)
    big_t = zeros(Float32, 128, 70)
    for idx in 1:70
        big_q[mod1(idx, 128), idx] = 1f0
        big_q[mod1(idx + 1, 128), idx] = Float32(idx) / 100f0
        big_t[:, idx] = big_q[:, idx]
    end
    big_m = match_descriptors(big_q, big_t; crosscheck=true)
    @test [(t.query, t.train) for t in big_m] == [(idx, idx) for idx in 1:70]
    @test all(iszero(t.distance) for t in big_m)
    # Float64 generic matcher path across both serial (7x9) and chunked (70x70) paths.
    q64 = Float64.(big_q)
    t64 = Float64.(big_t)
    @test match_descriptors(q64[:, 1:7], t64[:, 1:9]; crosscheck=true) == match_descriptors(big_q[:, 1:7], big_t[:, 1:9]; crosscheck=true)
    @test match_descriptors(q64, t64; crosscheck=true) == big_m
    @test match_descriptors(q64, t64; crosscheck=false) == match_descriptors(big_q, big_t; crosscheck=false)
    # Strict ratio inequality: best == ratio * second must be rejected.
    eq_q = zeros(Float32, 128, 1); eq_q[1, 1] = 1f0
    eq_t = zeros(Float32, 128, 2); eq_t[1, 2] = -1f0 # dists: 1.0 and 2.0 -> ratio 0.5 is exact equality
    @test isempty(match_descriptors(eq_q, eq_t; ratio=0.5))
    # Hybrid BLAS matcher: exact parity against direct _match_chunk! including near-identical
    # descriptors (~1e-10 sqdist where naive Float32 dot-product cancels), ties, zeros, and extreme scales.
    rng = Random.MersenneTwister(2026)
    qa = abs.(randn(rng, Float32, 128, 600))
    qb = abs.(randn(rng, Float32, 128, 600))
    for col in eachcol(qa); col ./= norm(col); end
    for col in eachcol(qb); col ./= norm(col); end
    # Embed near-identical pair (sqdist 1e-10 vs 4e-10), exact match, duplicate tie, and zero columns.
    qa[:, 1] .= 0f0; qa[1, 1] = 1f0
    qb[:, 1] .= 0f0; qb[1, 1] = 1f0; qb[2, 1] = 1f-5
    qb[:, 2] .= 0f0; qb[1, 2] = 1f0; qb[2, 2] = 2f-5
    qa[:, 2] .= qb[:, 10]
    qa[:, 3] .= qb[:, 20]; qb[:, 21] .= qb[:, 20] # duplicate exact tie
    qa[:, 4] .= 0f0; qb[:, 30] .= 0f0 # unique zero match
    for cc in (false, true)
        m_ref = DescriptorMatch[]
        rd_ref, ri_ref = SF._alloc_rev_buffers(size(qb, 2), cc)
        SF._match_chunk!(m_ref, rd_ref, ri_ref, qa, qb, 1:size(qa, 2), 0.64, cc)
        cc && SF._filter_crosscheck!(m_ref, ri_ref)
        m_hyb = SF._match_blas_hybrid(qa, qb, 0.64, cc)
        @test m_hyb !== nothing
        @test [(m.query, m.train) for m in m_hyb] == [(m.query, m.train) for m in m_ref]
        @test all(isapprox(m_hyb[k].distance, m_ref[k].distance; atol=1f-6, rtol=1f-6) for k in eachindex(m_ref))
        @test any(m -> m.query == 1 && m.train == 1, m_hyb)
        @test !any(m -> m.query == 3, m_hyb)
    end
    # Also exercise the public dispatch threshold (> 2M pairs when single-threaded) on a 1500x1500 pair.
    qa_big = hcat(qa, abs.(randn(rng, Float32, 128, 900)))
    qb_big = hcat(qb, abs.(randn(rng, Float32, 128, 900)))
    for col in eachcol(@view(qa_big[:, 601:end])); col ./= norm(col); end
    for col in eachcol(@view(qb_big[:, 601:end])); col ./= norm(col); end
    m_big_ref = DescriptorMatch[]
    rd_big, ri_big = SF._alloc_rev_buffers(size(qb_big, 2), true)
    SF._match_chunk!(m_big_ref, rd_big, ri_big, qa_big, qb_big, 1:size(qa_big, 2), 0.64, true)
    SF._filter_crosscheck!(m_big_ref, ri_big)
    m_big = match_descriptors(qa_big, qb_big; ratio=0.8, crosscheck=true)
    @test [(m.query, m.train) for m in m_big] == [(m.query, m.train) for m in m_big_ref]
    @test any(m -> m.query == 1 && m.train == 1, m_big)
    # Extreme magnitudes safely fall back from BLAS prefilter without overflow/underflow.
    @test SF._match_blas_hybrid(qa .* 1f12, qb .* 1f12, 0.64, true) === nothing
    @test SF._match_blas_hybrid(qa .* 1f-12, qb .* 1f-12, 0.64, true) === nothing
    @test !isempty(match_descriptors(qa .* 1f12, qb .* 1f12; ratio=0.8, crosscheck=true))
    @test !isempty(match_descriptors(qa .* 1f-12, qb .* 1f-12; ratio=0.8, crosscheck=true))
    @test_throws DimensionMismatch match_descriptors(zeros(127,2),b)
    @test_throws ArgumentError match_descriptors(a,b;ratio=1)
    @test_throws ArgumentError match_descriptors(a,fill(NaN,128,2))
end

@testset "L2 ratio and mutual matching" begin
    test_matching()
end

@noinline function test_stability_and_determinism()
    a = fixture(64, 80)
    dst = similar(a)
    tmp = similar(a)
    c = SIFTConfig()
    gp = @inferred gaussian_pyramid(a, c)
    dp = @inferred dog_pyramid(gp)
    @inferred SF.grayscale_float(a)
    @inferred SF.double_image(a)
    @inferred SF.gaussian_blur!(dst, tmp, a, 1.6)
    @inferred SF.gaussian_blur!(dst, a, 1.6)
    @inferred SF.gaussian_blur(a, 1.6)
    @inferred SF.is_extremum(dp[1], 10, 10, 2)
    @inferred SF.derivatives(dp[1], 10, 10, 2)
    @inferred Nothing SF.localize(dp[1], 10, 10, 2, c)

    ang = Float64[]
    sizehint!(ang, 8)
    h36 = Memory{Float64}(undef, 36)
    s36 = Memory{Float64}(undef, 36)
    wtab = Vector{Float32}(undef, 64)
    ori_ws = SF.OrientationWorkspace(64)
    @inferred SF._orientations!(ang, h36, s36, wtab, gp[1][2], 16, 16, 1.6)
    @inferred SF.orientations!(ang, ori_ws, gp[1][2], 16, 16, 1.6)
    @inferred SF.orientations!(ang, h36, s36, gp[1][2], 16, 16, 1.6)
    @inferred SF.orientations(gp[1][2], 16, 16, 1.6)

    out128 = Vector{Float32}(undef, 128)
    h128 = Memory{Float64}(undef, 128)
    ws = SF.DescriptorWorkspace(256)
    @inferred SF._descriptor!(out128, ws, gp[1][2], 16.0, 16.0, 1.6, 0.2f0)
    @inferred SF.descriptor!(out128, ws, gp[1][2], 16.0, 16.0, 1.6, 0.2f0)
    @inferred SF.descriptor!(out128, h128, gp[1][2], 16.0, 16.0, 1.6, 0.2f0)
    @inferred SF.descriptor(gp[1][2], 16.0, 16.0, 1.6, 0.2f0)
    kp, desc = @inferred sift(a)
    @inferred sift(a; config=SIFTConfig(rootsift=true))
    @inferred rootsift(desc)
    @inferred match_descriptors(desc, desc; crosscheck=true)

    # Zero-allocation assertions on pre-allocated hot kernels (including a true extremum solve)
    dogs_ext = [Float32[1 - 0.05 * ((x - 10.2)^2 + (y - 9.7)^2 + (l - 3.15)^2)
                        for y in 1:21, x in 1:21] for l in 1:5]
    SF.is_extremum(dogs_ext, 10, 10, 3)
    SF.derivatives(dogs_ext, 10, 10, 3)
    SF.localize(dogs_ext, 10, 10, 3, c)
    @test (@allocated SF.is_extremum(dogs_ext, 10, 10, 3)) == 0
    @test (@allocated SF.derivatives(dogs_ext, 10, 10, 3)) == 0
    @test (@allocated SF.localize(dogs_ext, 10, 10, 3, c)) == 0
    @test (@allocated SF._orientations!(ang, h36, s36, wtab, gp[1][2], 16, 16, 1.6)) == 0
    @test (@allocated SF.orientations!(ang, ori_ws, gp[1][2], 16, 16, 1.6)) == 0
    @test (@allocated SF._descriptor!(out128, ws, gp[1][2], 16.0, 16.0, 1.6, 0.2f0)) == 0
    @test (@allocated SF.descriptor!(out128, ws, gp[1][2], 16.0, 16.0, 1.6, 0.2f0)) == 0
    @test (@allocated SF.sqdist128(desc, 1, desc, 2)) == 0
    k_blur = Memory{Float32}(undef, 5)
    fill!(k_blur, 0.1f0)
    SF._blur_cols!(tmp, a, k_blur, 4, 1:size(a, 2))
    SF._blur_rows!(dst, tmp, k_blur, 4, 1:size(a, 2))
    @test (@allocated SF._blur_cols!(tmp, a, k_blur, 4, 1:size(a, 2))) == 0
    @test (@allocated SF._blur_rows!(dst, tmp, k_blur, 4, 1:size(a, 2))) == 0

    # Bitwise identity between single-chunk and multi-chunk execution
    b_full = SF.double_image(a)
    b_split = similar(b_full)
    SF._double_image_cols!(b_split, a, 1:80)
    SF._double_image_cols!(b_split, a, 81:160)
    @test b_split == b_full

    nkp = length(kp)
    desc_split = Matrix{Float32}(undef, 128, nkp)
    mid = nkp ÷ 2
    SF._build_descriptors_range!(desc_split, kp, gp, c.first_octave, 1:mid)
    SF._build_descriptors_range!(desc_split, kp, gp, c.first_octave, (mid + 1):nkp)
    @test desc_split == desc

    # Verify _build_descriptors_range! handles cleared levels[1] (as in _build_pyramid_and_detect)
    # on a >256-pixel tall octave level with a large-scale keypoint.
    tall_lvl = Float32[x / 320 for y in 1:320, x in 1:320]
    empty_lvl = Matrix{Float32}(undef, 0, 0)
    cleared_gp = [[empty_lvl, tall_lvl, empty_lvl, empty_lvl]]
    tall_kp = [SIFTKeypoint(160.0f0, 160.0f0, 20.0f0, 0.3f0, 0.1f0, 0, 1)]
    tall_desc = Matrix{Float32}(undef, 128, 1)
    SF._build_descriptors_range!(tall_desc, tall_kp, cleared_gp, 0, 1:1)
    @test tall_desc[:, 1] == SF.descriptor(tall_lvl, 160.0, 160.0, 20.0, 0.3f0)

    # Verify 4-aligned matcher chunking matches single-chunk execution bit-for-bit
    m_single = DescriptorMatch[]
    rd_s, ri_s = SF._alloc_rev_buffers(nkp, true)
    SF._match_chunk!(m_single, rd_s, ri_s, desc, desc, 1:nkp, 0.64, true)
    SF._filter_crosscheck!(m_single, ri_s)

    m_c1, m_c2 = DescriptorMatch[], DescriptorMatch[]
    rd1, ri1 = SF._alloc_rev_buffers(nkp, true)
    rd2, ri2 = SF._alloc_rev_buffers(nkp, true)
    split4 = 4 * ((nkp ÷ 4) ÷ 2)
    SF._match_chunk!(m_c1, rd1, ri1, desc, desc, 1:split4, 0.64, true)
    SF._match_chunk!(m_c2, rd2, ri2, desc, desc, (split4 + 1):nkp, 0.64, true)
    for j in 1:nkp
        if rd2[j] < rd1[j]
            rd1[j] = rd2[j]
            ri1[j] = ri2[j]
        end
    end
    m_chunked = vcat(m_c1, m_c2)
    SF._filter_crosscheck!(m_chunked, ri1)
    @test m_chunked == m_single
end

@testset "Type stability, zero-allocation kernels, and chunk determinism" begin
    test_stability_and_determinism()
end

include("self_contained_validation.jl")
include("validation_report.jl")
include("examples_test.jl")
