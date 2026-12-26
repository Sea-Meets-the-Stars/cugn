"""
    qg_drifters.jl

Advect virtual Lagrangian drifters through QG velocity fields using Drifters.jl.

Depends on: qg_grid.jl (must be included first)

Usage:
    include("qg_grid.jl")
    include("qg_drifters.jl")
    results = run_drifters(; t_start=5001, n_days=30, n_drifters_per_side=64)
"""

using Drifters
using Drifters: DataFrames, DataFrame, groupby, combine, nrow

"""
    load_uv_arrays(nc_path::String, t_idx::Int, dx::Float64, dy::Float64; lev::Int=1)

Load a single velocity snapshot from the NetCDF file, normalize to grid units/s,
and apply C-grid staggering shift.

Returns: (u_grid::Matrix{Float64}, v_grid::Matrix{Float64})
"""
function load_uv_arrays(nc_path::String, t_idx::Int, dx::Float64, dy::Float64; lev::Int=1)
    ds = NCDataset(nc_path, "r")
    u_phys = ds["u"][:, :, lev, t_idx]  # m/s
    v_phys = ds["v"][:, :, lev, t_idx]  # m/s
    close(ds)

    # Normalize to grid units per second
    u_grid = u_phys ./ dx
    v_grid = v_phys ./ dy

    # Apply C-grid shift: pyqg velocities are at cell centers,
    # but Drifters.jl expects C-grid staggering where u[i,j] is at (i-1, j-1/2)
    # and v[i,j] is at (i-1/2, j-1)
    to_C_grid!(u_grid, dims=1)
    to_C_grid!(v_grid, dims=2)

    return u_grid, v_grid
end

"""
    deploy_drifters(n_per_side::Int, nx::Int;
        box_center_x::Float64=NaN, box_center_y::Float64=NaN,
        box_size_km::Float64=NaN, drifter_spacing_km::Float64=NaN,
        dx::Float64=3906.25)

Create initial drifter positions on a regular sub-grid.
Positions are in grid-index coordinates (0 to nx).

If box_size_km is specified (not NaN), deploys drifters in a box centered at
(box_center_x, box_center_y) with the given spacing. Otherwise, deploys
uniformly across the full domain (original behavior).

Returns: (x0::Vector{Float64}, y0::Vector{Float64})
"""
function deploy_drifters(n_per_side::Int, nx::Int;
    box_center_x::Float64=NaN, box_center_y::Float64=NaN,
    box_size_km::Float64=NaN, drifter_spacing_km::Float64=NaN,
    dx::Float64=3906.25)

    if !isnan(box_size_km)
        # Box deployment mode
        isnan(box_center_x) && (box_center_x = nx / 2.0)
        isnan(box_center_y) && (box_center_y = nx / 2.0)
        isnan(drifter_spacing_km) && (drifter_spacing_km = 10.0)

        spacing_grid = drifter_spacing_km * 1000.0 / dx
        box_size_grid = box_size_km * 1000.0 / dx
        n_side = Int(floor(box_size_km / drifter_spacing_km)) + 1

        half_extent = (n_side - 1) * spacing_grid / 2.0
        offsets_x = range(box_center_x - half_extent, step=spacing_grid, length=n_side)
        offsets_y = range(box_center_y - half_extent, step=spacing_grid, length=n_side)

        x0 = Float64[]
        y0 = Float64[]
        for yy in offsets_y, xx in offsets_x
            push!(x0, mod(xx, nx))
            push!(y0, mod(yy, nx))
        end
        return x0, y0
    else
        # Full-domain deployment (original behavior)
        spacing = nx / n_per_side
        offsets = range(spacing/2, stop=nx - spacing/2, length=n_per_side)

        x0 = Float64[]
        y0 = Float64[]
        for yy in offsets, xx in offsets
            push!(x0, xx)
            push!(y0, yy)
        end
        return x0, y0
    end
end

"""
    run_drifters(; nc_path=nothing, t_start=5001, n_days=30,
                   n_per_side=64, lev=1, record_interval=1,
                   box_center_x=NaN, box_center_y=NaN,
                   box_size_km=NaN, drifter_spacing_km=NaN)

Run drifter advection through the QG flow field.

Arguments:
- nc_path: path to QG NetCDF file (defaults to \$OS_DATA/QG/...)
- t_start: starting time index in the NetCDF (1-based)
- n_days: number of days to advect
- n_per_side: drifters per side of the deployment grid (total = n_per_side^2)
- lev: vertical level (1=upper, 2=lower)
- record_interval: record positions every N days
- box_center_x, box_center_y: center of deployment box in grid units (NaN = full domain)
- box_size_km: box side length in km (NaN = full domain)
- drifter_spacing_km: spacing between drifters in km (NaN = default 10 km)

Returns: NamedTuple with fields:
- trajectories: DataFrame with (ID, x, y, t, x_m, y_m) columns
- dx: grid spacing in meters
- nx: grid size
- n_drifters: total number of drifters
"""
function run_drifters(; nc_path=nothing, t_start::Int=5001, n_days::Int=30,
                       n_per_side::Int=64, lev::Int=1, record_interval::Int=1,
                       box_center_x::Float64=NaN, box_center_y::Float64=NaN,
                       box_size_km::Float64=NaN, drifter_spacing_km::Float64=NaN)
    if isnothing(nc_path)
        nc_path = joinpath(ENV["OS_DATA"], "QG", "QGModelOutput20years.nc")
    end

    # Get grid info
    ds = NCDataset(nc_path, "r")
    x_coord = ds["x"][:]
    nx = length(x_coord)
    dx = x_coord[2] - x_coord[1]
    dy = dx  # square grid
    close(ds)

    dt_seconds = 86400.0  # 1 day between snapshots

    # Deploy drifters
    x0, y0 = deploy_drifters(n_per_side, nx;
        box_center_x=box_center_x, box_center_y=box_center_y,
        box_size_km=box_size_km, drifter_spacing_km=drifter_spacing_km, dx=dx)
    n_drifters = length(x0)
    if !isnan(box_size_km)
        println("Deploying $n_drifters drifters in $(box_size_km)km box")
    else
        println("Deploying $n_drifters drifters on $(n_per_side)x$(n_per_side) grid")
    end

    # Initialize trajectory storage
    traj = DataFrame(ID=Int[], x=Float64[], y=Float64[], t=Float64[])

    # Record initial positions
    t_abs = 0.0
    for i in 1:n_drifters
        push!(traj, (ID=i, x=x0[i], y=y0[i], t=t_abs))
    end

    # Load first velocity field
    println("Loading initial velocity field (t_idx=$t_start)...")
    u0, v0 = load_uv_arrays(nc_path, t_start, dx, dy; lev=lev)

    # Time-stepping loop
    for day in 1:n_days
        t_idx_next = t_start + day

        # Load next velocity field
        u1, v1 = load_uv_arrays(nc_path, t_idx_next, dx, dy; lev=lev)

        # Build FlowFields (time spans one day in seconds)
        F = FlowFields(u0, u1, v0, v1, [0.0, dt_seconds])

        # Build Individuals
        I = Individuals(F, x0, y0)

        # Integrate one day
        ∫!(I)

        # Update positions (with periodic wrapping)
        # 📌 is Matrix{Vector{Float64}} of size (1, n_drifters)
        # Each I.📌[1,i] is a [x, y] vector
        for i in 1:n_drifters
            pos = I.📌[1, i]
            x0[i] = mod(pos[1], nx)
            y0[i] = mod(pos[2], nx)
        end

        # Record positions
        t_abs += dt_seconds
        if day % record_interval == 0
            for i in 1:n_drifters
                push!(traj, (ID=i, x=x0[i], y=y0[i], t=t_abs))
            end
        end

        # Advance velocity fields
        u0, v0 = u1, v1

        if day % 10 == 0
            println("  Day $day/$n_days complete")
        end
    end

    # Add physical coordinates
    traj.x_m = traj.x .* dx
    traj.y_m = traj.y .* dy

    println("Done. $(nrow(traj)) trajectory records for $n_drifters drifters over $n_days days.")

    return (trajectories=traj, dx=dx, nx=nx, n_drifters=n_drifters)
end

"""
    run_drifters_list(; pos_path, out_path, nc_path=nothing, t_start=5001,
                        n_days=30, lev=1, verbose=true)

Advect drifters from a list of start positions (claude_prompts/qg_drifters.md,
Execution prompt 1). The advection is that of run_drifters: one day at a time
between two daily snapshots, with FlowFields, ∫! and to_C_grid! (through
load_uv_arrays). Only the input and the output differ: the start positions
come from a NetCDF file, and the daily positions go into arrays, not into a
DataFrame.

Arguments:
- pos_path: NetCDF file with x_km, y_km (drifter), start positions in km in
  the model's own x, y (grid coordinate = x_km / dx_km)
- out_path: NetCDF file to write: x_km, y_km (day, drifter in C/Python order),
  float64, wrapped into the periodic domain
- nc_path: path to QG NetCDF file (defaults to \$OS_DATA/QG/...)
- t_start: starting time index in the NetCDF (1-based)
- n_days: number of days to advect; n_days + 1 positions are written
- lev: vertical level (1=upper, 2=lower)
- verbose: print progress

Returns: NamedTuple (wall_s, cpu_s, n_drifters): wall and CPU time of the
advection loop, snapshot reading included, output writing excluded.

Generated by JXP and Claude
"""
function run_drifters_list(; pos_path::String, out_path::String, nc_path=nothing,
                            t_start::Int=5001, n_days::Int=30, lev::Int=1,
                            verbose::Bool=true)
    if isnothing(nc_path)
        nc_path = joinpath(ENV["OS_DATA"], "QG", "QGModelOutput20years.nc")
    end

    # Grid info, as in run_drifters
    ds = NCDataset(nc_path, "r")
    x_coord = ds["x"][:]
    close(ds)
    nx = length(x_coord)
    dx = x_coord[2] - x_coord[1]
    dy = dx  # square grid
    dx_km = dx / 1000.0
    dt_seconds = 86400.0  # 1 day between snapshots

    # Start positions: km -> grid coordinates, wrapped as deploy_drifters does
    ds = NCDataset(pos_path, "r")
    x0 = mod.(Float64.(ds["x_km"][:]) ./ dx_km, nx)
    y0 = mod.(Float64.(ds["y_km"][:]) ./ dx_km, nx)
    close(ds)
    n_drifters = length(x0)

    # Positions in grid coordinates; (drifter, day) in Julia's memory order
    X = Array{Float64}(undef, n_drifters, n_days + 1)
    Y = Array{Float64}(undef, n_drifters, n_days + 1)
    X[:, 1] = x0
    Y[:, 1] = y0

    # CPU time (all threads) of this process [s], from /proc (user + system)
    function cpu_seconds()
        f = split(split(read("/proc/self/stat", String), ")")[end])
        return (parse(Int, f[12]) + parse(Int, f[13])) / 100.0
    end
    wall0, cpu0 = time(), cpu_seconds()

    u0, v0 = load_uv_arrays(nc_path, t_start, dx, dy; lev=lev)
    for day in 1:n_days
        u1, v1 = load_uv_arrays(nc_path, t_start + day, dx, dy; lev=lev)
        F = FlowFields(u0, u1, v0, v1, [0.0, dt_seconds])
        I = Individuals(F, x0, y0)
        ∫!(I)
        # New positions, with periodic wrapping
        for i in 1:n_drifters
            pos = I.📌[1, i]
            x0[i] = mod(pos[1], nx)
            y0[i] = mod(pos[2], nx)
        end
        X[:, day + 1] = x0
        Y[:, day + 1] = y0
        u0, v0 = u1, v1
        if verbose && day % 50 == 0
            println("  Day $day/$n_days, $(round(time() - wall0, digits=1)) s")
            flush(stdout)
        end
    end
    wall_s, cpu_s = time() - wall0, cpu_seconds() - cpu0

    # Write the arrays; NCDatasets reverses the dimension order for C/Python
    NCDataset(out_path, "c") do out
        defDim(out, "drifter", n_drifters)
        defDim(out, "day", n_days + 1)
        for (name, A) in (("x_km", X), ("y_km", Y))
            v = defVar(out, name, Float64, ("drifter", "day"),
                       attrib=Dict("units" => "km"))
            v[:, :] = A .* dx_km
        end
        out.attrib["advector"] = "julia Drifters.jl, run_drifters_list"
        out.attrib["positions"] = "wrapped into the periodic domain"
        out.attrib["t_start_1based"] = t_start
        out.attrib["wall_s"] = wall_s
        out.attrib["cpu_s"] = cpu_s
        out.attrib["nthreads"] = Threads.nthreads()
        out.attrib["maxrss_gb"] = Sys.maxrss() / 1e9
        out.attrib["julia_version"] = string(VERSION)
        out.attrib["drifters_version"] = string(pkgversion(Drifters))
    end
    return (wall_s=wall_s, cpu_s=cpu_s, n_drifters=n_drifters)
end
