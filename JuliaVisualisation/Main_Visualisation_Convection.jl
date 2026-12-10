# ============================================================================ #
# Visualisation of MDOODZ thermal-convection runs (e.g. ThermalConvection2D_Ref)
#
#   julia --project=JuliaVisualisation JuliaVisualisation/Main_Visualisation_Convection.jl \
#         [RUN_DIR] [FIRST LAST STEP] [--modeldir DIR [--name RUN]]
#
# RUN_DIR      folder with Output*.gzip.h5 (and the screen log <SET>.log, optional);
#              default: settings below
# FIRST LAST STEP  output steps for the snapshots (default: all Output files)
# --modeldir DIR   also export the comparison data to DIR/MDOODZ/RUN/ (model folder
#              of ThermalConvection.jl, e.g. models/03_IH_ref; it must exist):
#              timeseries.dat, the input .txt (+ .txt.orig), run_info.txt (from the
#              mdoodz_run run folder, if found) and info.txt (host, date, commit of
#              this script, source folder, step/time range, scales used)
# --name RUN   run name in DIR/MDOODZ/ (default: name of RUN_DIR)
#
# Everything is nondimensional (as CitcomCU / ThermalConvection.jl):
#   t* = t κ/D²,  q* = q D/(k ΔT),  V* = V D/κ,  T* = (T - T_s)/ΔT,
#   η* = η/η0,    ε̇* = ε̇ D²/κ;  D = model height (from the file).
#
# Diagnostics as in ThermalConvection.jl (ConvectionSFD.jl): q_top from MDOODZ's second-order
# boundary stencil, plateness with the same interpolation, M = Vrms_surf/Vrms.
#
# Output (in RUN_DIR/_conv/):
#   timeseries.dat   same columns as ThermalConvection.jl's timeseries.dat:
#                    step time dt q_top q_bot Vrms Vrms_surf mobility plateness
#                    T_mean eta_min eta_max stokes_it n_fact
#                    - every time step from TimeSeries of the last Output file
#                    - plateness, eta_min, eta_max only at output steps (NaN otherwise)
#                    - stokes_it = linear Stokes solves, n_fact = Cholesky
#                      factorisations per step, from <SET>.log (NaN without log)
#   TimeSeries.png   q*, Vrms*, M, <T>* vs t* (+ optional comparison runs)
#   Snapshot_<step>.png  T*, log10 η*, log10 ε̇II* (+ optional log10 ε̇pl*)
# ============================================================================ #
import Pkg
Pkg.activate(normpath(joinpath(@__DIR__, ".")))
using HDF5, Printf, Statistics, DelimitedFiles
using CairoMakie

# ------------------------------- settings ----------------------------------- #
const settings = (
    run_dir   = "/home/fuchs/MDOODZ_runs/T6",
    set_name  = "ThermalConvection2D_Ref",   # log file <set_name>.log in run_dir
    # physical parameters of the setup (must match the .txt)
    ΔT   = 1300.0,        # K
    T_s  = 273.15,        # K, surface temperature
    κ    = 1.0e-6,        # m²/s
    k    = 4.125,         # W/m/K
    η0   = 1.01583e23,    # Pa s, viscosity at T* = 1
    ρ    = 3300.0, g = 9.81, α = 1.0e-5,     # only for Ra in the header
    Q    = 10.0,          # nondim. internal heating (header only)
    rheology = "plastic", # header only
    # snapshots
    plot_snapshots = true,
    plot_plastic   = false,          # 4th panel: plastic strain rate
    T_levels       = 0.1:0.1:2.0,    # isotherms in T*
    Myr_per_tstar  = nothing,        # nothing: computed from D and κ
    # comparison runs for the time-series plot: (label, path to timeseries.dat)
    compare = Tuple{String,String}[
        # ("StagFDTools 768x96", "/home/fuchs/projects/ThermalConvection.jl/output/IH_ref_Ra1e5_Q10_sy4e3_768x96/timeseries.dat"),
    ],
    t_range     = nothing,           # time-series x range in t*, e.g. (0.0, 0.002); nothing: all
    px_per_unit = 2,
)
const yr = 365.25*24*3600

# ------------------------------- helpers ------------------------------------ #
# MDOODZ writes Output%05d.gzip.h5: five digits, six from step 100000 on -> sort by step,
# not by name (lexically Output100000 < Output99800)
stepof(f)     = parse(Int, match(r"^Output(\d+)\.gzip\.h5$", f)[1])
outfiles(dir) = sort(filter(f -> occursin(r"^Output\d{5,}\.gzip\.h5$", f), readdir(dir)), by = stepof)

function read_grid(file)
    h5open(file, "r") do h
        p  = read(h, "Model/Params")
        (t = p[1], Lx = p[2], Lz = p[3], nvx = Int(p[4]), nvz = Int(p[5]), dt = p[8],
         xc = Float64.(read(h, "Model/xc_coord")), zc = Float64.(read(h, "Model/zc_coord")),
         xv = Float64.(read(h, "Model/xg_coord")), zv = Float64.(read(h, "Model/zg_coord")))
    end
end

# iterations per step from the screen log: linear solves and factorisations
function solver_counts(logfile)
    its, fac = Dict{Int,Int}(), Dict{Int,Int}()
    isfile(logfile) || return its, fac
    step = 0
    for l in eachline(logfile)
        m = match(r"Time step (\d+) ", l)
        if m !== nothing
            step = parse(Int, m[1]); its[step] = 0; fac[step] = 0; continue
        end
        step == 0 && continue
        occursin("direct Stokes solver =", l) && (its[step] += 1)
        occursin("Cholesky factors of", l)    && (fac[step] += 1)
    end
    return its, fac
end

# plateness P = 1 - f80: f80 = fraction of the surface that carries 80 % of the surface
# deformation |dVx/dx| (Tackley 2000; Fuchs & Becker 2019), linear interpolation inside
# the last cell; same definition as plateness() in ThermalConvection.jl (ConvectionSFD.jl)
function plateness(vx_surf; frac = 0.8)
    e   = sort(abs.(diff(vx_surf)), rev = true)      # uniform dx: |dVx| ∝ |dVx/dx|
    tot = sum(e)
    tot > 0 || return NaN
    c   = cumsum(e)
    k   = findfirst(>=(frac * tot), c)
    k === nothing && return NaN
    prev = k == 1 ? 0.0 : c[k-1]
    f80 = (k - 1 + (frac * tot - prev) / e[k]) / length(e)
    return 1.0 - f80
end

function read_snapshot(file, g)
    ncx, ncz = g.nvx - 1, g.nvz - 1
    h5open(file, "r") do h
        T   = reshape(Float64.(read(h, "Centers/T")),      ncx, ncz)
        η   = reshape(Float64.(read(h, "Centers/eta_n")),  ncx, ncz)
        exx = reshape(Float64.(read(h, "Centers/exxd")),   ncx, ncz)
        ezz = reshape(Float64.(read(h, "Centers/ezzd")),   ncx, ncz)
        exz = reshape(Float64.(read(h, "Vertices/exz")),   g.nvx, g.nvz)
        Vx  = reshape(Float64.(read(h, "VxNodes/Vx")),     ncx + 1, ncz + 2)
        epl = settings.plot_plastic ? reshape(Float64.(read(h, "Centers/eII_pl")), ncx, ncz) : nothing
        eyy = .-(exx .+ ezz)
        exz2 = 0.25 .* (exz[1:end-1,1:end-1].^2 .+ exz[2:end,1:end-1].^2 .+ exz[1:end-1,2:end].^2 .+ exz[2:end,2:end].^2)
        eII = sqrt.(0.5 .* (exx.^2 .+ eyy.^2 .+ ezz.^2) .+ exz2)
        (T = T, η = η, eII = eII, epl = epl, vx_surf = Vx[:, ncz + 1])   # top row inside the domain
    end
end

# --- comparison data for ThermalConvection.jl: DIR/MDOODZ/<run>/ ------------ #
function gitdesc(path)
    try
        c = readchomp(`git -C $path rev-parse --short HEAD`)
        isempty(readchomp(`git -C $path status --porcelain --untracked-files=no`)) ? c : c * "-dirty"
    catch
        "unknown"
    end
end

# run folder of mdoodz_run (inputs, run_info.txt): RUN_DIR itself (no data folder) or
# $MDOODZMODDIR/<same name> (RUN_DIR = $MDOODZ_DATADIR/<name>)
function run_folder(dir)
    isfile(joinpath(dir, "run_info.txt")) && return dir
    md = get(ENV, "MDOODZMODDIR", "")
    dd = get(ENV, "MDOODZ_DATADIR", "")
    (isempty(md) || isempty(dd) || !isdir(dd)) && return nothing
    rel = relpath(realpath(dir), realpath(dd))
    startswith(rel, "..") && return nothing
    cand = joinpath(md, rel)
    isfile(joinpath(cand, "run_info.txt")) ? cand : nothing
end

function export_comparison(dir, out, modeldir, name, S; t, steps, nfiles)
    isdir(modeldir) || error("--modeldir: model folder $modeldir does not exist")
    rd = joinpath(modeldir, "MDOODZ", name); mkpath(rd)
    cp(joinpath(out, "timeseries.dat"), joinpath(rd, "timeseries.dat"), force = true)
    rf = run_folder(dir)
    src = rf === nothing ? dir : rf
    copied = String[]
    # input files = .txt / .txt.orig with MDOODZ keys (not copy_info.txt etc.)
    isinput(f) = (endswith(f, ".txt") || endswith(f, ".txt.orig")) &&
                 any(l -> occursin(r"^\s*writer_step\s*=", l), eachline(joinpath(src, f)))
    for f in readdir(src)
        if f == "run_info.txt" || isinput(f)
            cp(joinpath(src, f), joinpath(rd, f), force = true); chmod(joinpath(rd, f), 0o644); push!(copied, f)
        end
    end
    isempty(filter(f -> endswith(f, ".txt") && f != "run_info.txt", copied)) &&
        @warn "no input .txt found in $src"
    open(joinpath(rd, "info.txt"), "w") do io
        println(io, "code:       MDOODZ")
        println(io, "run:        $name")
        println(io, "host:       $(gethostname())")
        println(io, "date:       $(Libc.strftime("%Y-%m-%d %H:%M:%S", time()))")
        println(io, "script:     JuliaVisualisation/Main_Visualisation_Convection.jl, MDOODZ commit $(gitdesc(@__DIR__))")
        println(io, "source:     $(abspath(dir))  ($nfiles Output files)")
        println(io, "run folder: $(rf === nothing ? "not found" : abspath(rf))")
        println(io, "files:      timeseries.dat $(join(copied, " "))")
        @printf(io, "steps:      %d ... %d\n", steps[1], steps[end])
        @printf(io, "time:       t* = %.6e ... %.6e\n", t[1], t[end])
        @printf(io, "scales:     ΔT = %g K, T_s = %g K, κ = %g m²/s, k = %g W/m/K, η0 = %g Pa s\n",
                S.ΔT, S.T_s, S.κ, S.k, S.η0)
    end
    @info "comparison data: $rd ($(join(["timeseries.dat"; copied; "info.txt"], ", ")))"
end

# ------------------------------- main --------------------------------------- #
function main(argv)
    S   = settings
    # options --modeldir DIR, --name RUN; the rest are positional arguments
    args = String[]; modeldir = nothing; name = nothing
    k = 1
    while k <= length(argv)
        a = argv[k]
        if a in ("--modeldir", "--name")
            k < length(argv) || error("$a needs a value")
            a == "--modeldir" ? (modeldir = argv[k+1]) : (name = argv[k+1])
            k += 2
        elseif startswith(a, "--")
            error("unknown option $a (options: --modeldir DIR, --name RUN)")
        else
            push!(args, a); k += 1
        end
    end
    length(args) in (0, 1, 4) || error("arguments: [RUN_DIR] [FIRST LAST STEP] [--modeldir DIR [--name RUN]]")
    dir = length(args) >= 1 ? args[1] : S.run_dir
    isdir(dir) || error("$dir not found")
    name = name === nothing ? basename(realpath(dir)) : name   # realpath: RUN/data -> RUN
    modeldir === nothing || isdir(modeldir) || error("--modeldir: model folder $modeldir does not exist")
    files = outfiles(dir)
    isempty(files) && error("no Output*.gzip.h5 in $dir")
    steps = stepof.(files)
    if length(args) >= 4
        a, b, c = parse.(Int, args[2:4])
        sel = filter(s -> s >= a && s <= b && (s - a) % c == 0, steps)
    else
        sel = steps
    end
    out = joinpath(dir, "_conv"); mkpath(out)

    g    = read_grid(joinpath(dir, files[end]))
    D    = g.Lz
    tsc  = D^2 / S.κ                      # time scale [s]
    Vsc  = S.κ / D                        # velocity scale [m/s]
    qsc  = S.k * S.ΔT / D                 # heat-flux scale [W/m²]
    Esc  = S.κ / D^2                      # strain-rate scale [1/s]
    Myr  = S.Myr_per_tstar === nothing ? tsc / (1e6 * yr) : S.Myr_per_tstar
    Ra   = S.ρ * S.g * S.α * S.ΔT * D^3 / (S.κ * S.η0)
    @printf("D = %.1f km, t* = 1 <-> %.1f Myr, Ra = %.4g, grid %dx%d\n", D/1e3, Myr, Ra, g.nvx-1, g.nvz-1)

    # --- time series: whole history from the last output file ---------------
    lastfile = joinpath(dir, files[end])
    ts = h5open(lastfile, "r") do h
        Dict(k => Float64.(read(h, "TimeSeries/$k")) for k in
             ("Time_time", "q_top_time", "q_bottom_time", "Vrms_time", "Vrms_surf_time", "T_mean_time"))
    end
    nstep = steps[end] + 1                       # entries 0 ... last output step
    t     = ts["Time_time"][1:nstep] ./ tsc
    q_top = ts["q_top_time"][1:nstep] ./ qsc
    q_bot = ts["q_bottom_time"][1:nstep] ./ qsc
    Vrms  = ts["Vrms_time"][1:nstep] ./ Vsc
    Vsurf = ts["Vrms_surf_time"][1:nstep] ./ Vsc
    M     = [v > 0 ? s / v : 0.0 for (s, v) in zip(Vsurf, Vrms)]
    Tm    = (ts["T_mean_time"][1:nstep] .- S.T_s) ./ S.ΔT
    dt    = [0.0; diff(t)]

    its, fac = solver_counts(joinpath(dir, S.set_name * ".log"))
    isempty(its) && @warn "no $(S.set_name).log in $dir: stokes_it/n_fact = NaN"

    # --- snapshots (also give plateness and η range at output steps) --------
    Pl  = fill(NaN, nstep); ηmin = fill(NaN, nstep); ηmax = fill(NaN, nstep)
    for (f, s) in zip(files, steps)
        plot_it = S.plot_snapshots && (s in sel)   # η range and plateness: every output step
        file = joinpath(dir, f)
        gs   = read_grid(file)
        sn   = read_snapshot(file, gs)
        Pl[s+1]   = plateness(sn.vx_surf)
        ηmin[s+1] = minimum(sn.η) / S.η0
        ηmax[s+1] = maximum(sn.η) / S.η0
        plot_it || continue

        ts_ = gs.t / tsc
        xk, zk = gs.xc ./ 1e3, gs.zc ./ 1e3
        Tn = (sn.T .- S.T_s) ./ S.ΔT
        panels = Any[(Tn, "T*", :lajolla, (0.0, max(1.0, maximum(Tn)))),
                     (log10.(sn.η ./ S.η0), "log10 η/η0", :roma, nothing),
                     (log10.(max.(sn.eII ./ Esc, 1e-3)), "log10 ε̇II*", :viridis, nothing)]
        if S.plot_plastic
            push!(panels, (log10.(max.(sn.epl ./ Esc, 1e-3)), "log10 ε̇pl*", :viridis, nothing))
        end
        np  = length(panels)
        asp = (xk[end] - xk[1]) / (zk[end] - zk[1])
        wid = 1800
        fig = Figure(size = (wid, np * round(Int, wid / asp * 0.9) + 120), fontsize = 18)
        Label(fig[0, 1:2], @sprintf("%s   step %d   t* = %.5f  (%.1f Myr)   M = %.3f   q* = %.2f",
              basename(normpath(dir)), s, ts_, ts_ * Myr, M[s+1], q_top[s+1]), fontsize = 20, tellwidth = false)
        for (i, (F, lab, cmap, cr)) in enumerate(panels)
            ax = Axis(fig[i, 1], aspect = DataAspect(), ylabel = "z [km]",
                      xlabel = i == np ? "x [km]" : "", xticklabelsvisible = i == np)
            hm = cr === nothing ? heatmap!(ax, xk, zk, F, colormap = cmap) :
                                  heatmap!(ax, xk, zk, F, colormap = cmap, colorrange = cr)
            contour!(ax, xk, zk, Tn, levels = collect(S.T_levels), color = (:black, 0.6), linewidth = 0.7)
            Colorbar(fig[i, 2], hm, label = lab)
        end
        save(joinpath(out, @sprintf("Snapshot_%05d.png", s)), fig, px_per_unit = S.px_per_unit)
        @info "snapshot $s"
    end

    # --- timeseries.dat (ThermalConvection.jl format) -------------------------
    nx, nz = g.nvx - 1, g.nvz - 1
    open(joinpath(out, "timeseries.dat"), "w") do io
        @printf(io, "# MDOODZ  code=MDOODZ  model=%s  Ra=%.1f  Q=%.1f  heating=internal  rheology=%s  grid=%dx%d  aspect=%.1f\n",
                name, Ra, S.Q, S.rheology, nx, nz, g.Lx / g.Lz)
        println(io, "# step time dt q_top q_bot Vrms Vrms_surf mobility plateness T_mean eta_min eta_max stokes_it n_fact")
        for i in 1:nstep
            s  = i - 1
            si = haskey(its, s) ? string(its[s]) : (s == 0 ? "0" : "NaN")
            sf = haskey(fac, s) ? string(fac[s]) : (s == 0 ? "0" : "NaN")
            @printf(io, "%d %.10e %.6e %.10e %.10e %.10e %.10e %.6e %.6e %.10e %.4e %.4e %s %s\n",
                    s, t[i], dt[i], q_top[i], q_bot[i], Vrms[i], Vsurf[i], M[i], Pl[i], Tm[i],
                    ηmin[i], ηmax[i], si, sf)
        end
    end
    @info "wrote $(joinpath(out, "timeseries.dat")) ($nstep steps)"
    modeldir === nothing ||
        export_comparison(dir, out, modeldir, name, S; t = t, steps = (0, nstep - 1), nfiles = length(files))

    # --- time-series plot -----------------------------------------------------
    # fixed axis sizes (resize_to_layout!), so the panels always span the full width
    fig = Figure(fontsize = 18)
    ax  = [Axis(fig[i, 1], width = 1300, height = 210, ylabel = l, yscale = sc,
                xticklabelsvisible = i == 4, xlabel = i == 4 ? @sprintf("t*   (t* = 1 ↔ %.1f Gyr)", Myr/1e3) : "")
           for (i, (l, sc)) in enumerate([("q*_top", identity), ("Vrms*", log10), ("M", log10), ("<T>*", identity)])]
    linkxaxes!(ax...)
    i1  = 2                                       # skip step 0 (no flow yet)
    pos(x) = max.(x, 1e-6)
    lines!(ax[1], t[i1:end], q_top[i1:end], label = "MDOODZ")
    lines!(ax[2], t[i1:end], pos(Vrms[i1:end]))
    lines!(ax[3], t[i1:end], pos(M[i1:end]))
    lines!(ax[4], t[i1:end], Tm[i1:end])
    hlines!(ax[1], [S.Q], color = :gray, linestyle = :dash)
    hlines!(ax[3], [0.1], color = :gray, linestyle = :dash)
    for (lab, file) in S.compare
        isfile(file) || (@warn "comparison file not found: $file"; continue)
        d = readdlm(file, comments = true)
        lines!(ax[1], d[2:end, 2], d[2:end, 4], label = lab)
        lines!(ax[2], d[2:end, 2], pos(d[2:end, 6]))
        lines!(ax[3], d[2:end, 2], pos(d[2:end, 8]))
        lines!(ax[4], d[2:end, 2], d[2:end, 10])
    end
    S.t_range === nothing || xlims!(ax[4], S.t_range...)
    axislegend(ax[1], position = :rt)
    Label(fig[0, 1], basename(normpath(dir)), fontsize = 20, tellwidth = false)
    resize_to_layout!(fig)
    save(joinpath(out, "TimeSeries.png"), fig, px_per_unit = S.px_per_unit)
    @info "wrote $(joinpath(out, "TimeSeries.png"))"
end

main(ARGS)
