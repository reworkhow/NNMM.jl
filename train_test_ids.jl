function require_columns(df::DataFrame, columns, label::AbstractString)
    available = Set(propertynames(df))
    missing_columns = [column for column in columns if column ∉ available]
    isempty(missing_columns) || error(
        "$label is missing required columns: $(join(string.(missing_columns), ", "))",
    )
end

function normalize_ids!(df::DataFrame, label::AbstractString)
    require_columns(df, [:ID], label)
    any(ismissing, df.ID) && error("$label contains missing IDs.")
    df.ID = strip.(string.(df.ID))
    any(isempty, df.ID) && error("$label contains empty IDs.")
    duplicated = unique(df.ID[nonunique(df, :ID)])
    isempty(duplicated) || error(
        "$label contains duplicate IDs: $(join(first(duplicated, min(10, length(duplicated))), ", "))",
    )
    return df
end

function read_id_file(path::AbstractString, label::AbstractString)
    df = CSV.read(path, DataFrame; types=Dict(:ID=>String))
    normalize_ids!(df, label)
    ncol(df) == 1 || error("$label must contain exactly one column named ID.")
    return Vector{String}(df.ID)
end

function require_ids(df::DataFrame, ids::Vector{String}, label::AbstractString)
    absent = setdiff(ids, df.ID)
    isempty(absent) || error(
        "$label is missing requested IDs: $(join(first(absent, min(10, length(absent))), ", "))",
    )
end

function rows_in_id_order(df::DataFrame, ids::Vector{String})
    row_for_id = Dict(id => row for (row, id) in enumerate(df.ID))
    return copy(df[[row_for_id[id] for id in ids], :])
end

read_id_table(path,label) = normalize_ids!(CSV.read(path,DataFrame;types=Dict(:ID=>String)),label)
