# Based on OGC best practises (8.4.  Application)
cwlVersion: v1.2
$namespaces:
  s: https://schema.org/
  js: https://json-schema.org/
$schemas:
- http://schema.org/version/latest/schemaorg-current-http.rdf
$graph:
- class: Workflow
  id: main
  label: GRSprocessor CWL
  doc: Atmospheric correction (GRS) of a Sentinel-2 L1C SAFE product into a L2A GRS product (Zarr store)
  requirements:
    InlineJavascriptRequirement: {}
  inputs:
    bucket_name:
      type: string
      doc: S3 bucket holding input_file, cams_file and dem_file
    input_file:
      type: string
      doc: Path (key) of the L1C SAFE product within bucket_name
    cams_file:
      type: ["null", string]
      doc: Path (key) of the CAMS netCDF file within bucket_name
    resolution:
      type: ["null", int]
      doc: spatial resolution of the scene pixels
    no_clobber:
      type: boolean
      doc: Do not process <input_file> if <output_file> already exists.
      default: True
    dem_file:
      type: ["null", string]
      doc: Path (key) of the DEM geotiff file within bucket_name (already subset for the S2 tile)
  steps:
    retrieve_all:
      run: '#retrieve_all'
      in:
        bucket_name: bucket_name
        input_file: input_file
        cams_file: cams_file
        dem_file: dem_file
      out:
        [input_data, cams_data, dem_data]
    bench_run:
      run: '#bench_chain'
      in:
        input_file: retrieve_all/input_data
        cams_file: retrieve_all/cams_data
        resolution: resolution
        no_clobber: no_clobber
        dem_file: retrieve_all/dem_data
      out:
        [product]
  outputs:
    product:
      type: Directory[]
      outputSource: bench_run/product

- class: CommandLineTool
  id: retrieve_all
  doc: |
    Download input_file (SAFE prefix, as a Directory) and the optional cams_file/dem_file
    (single objects, as Files) from bucket_name in a single container invocation.
  baseCommand: ["/bin/sh", "-c"]
  arguments:
    - position: 1
      valueFrom: |
        ${
          var key = inputs.input_file.replace(/\/+$/, '');
          var safe = key.split('/').pop();
          if (!/\.SAFE$/.test(safe)) { safe = safe + '.SAFE'; }
          var out = runtime.outdir;
          var cmd = 'set -e; cd "' + out + '" && mkdir -p staging cams dem'
            + ' && download_from_s3 --bucket "' + inputs.bucket_name + '" --path "' + key + '/" --out staging'
            + ' && mtd=$(find staging -name MTD_MSIL1C.xml -print | head -n 1)'
            + ' && if [ -n "$mtd" ]; then src=$(dirname "$mtd"); else src=staging; fi'
            + ' && mv "$src" "' + safe + '"';
          if (inputs.cams_file) {
            cmd += ' && download_from_s3 --bucket "' + inputs.bucket_name + '" --path "' + inputs.cams_file + '" --out cams';
          }
          if (inputs.dem_file) {
            cmd += ' && download_from_s3 --bucket "' + inputs.bucket_name + '" --path "' + inputs.dem_file + '" --out dem';
          }
          return cmd;
        }
  hints:
    DockerRequirement:
      dockerPull: artifactory.cnes.fr/platform-incub-docker-prod-local/cwl-processing/cwl_helpers:v1.3.3
    ResourceRequirement:
      ramMax: 4000
  requirements:
    NetworkAccess:
      networkAccess: true
    InlineJavascriptRequirement: {}
    ToolTimeLimit:
      timelimit: 3600
  inputs:
    bucket_name:
      type: string
    input_file:
      type: string
      doc: Bucket-relative prefix of the SAFE product. A trailing "/" is added automatically if missing.
    cams_file:
      type: ["null", string]
    dem_file:
      type: ["null", string]
  outputs:
    input_data:
      type: Directory
      outputBinding:
        glob: $(runtime.outdir)/*.SAFE
    cams_data:
      type: ["null", File]
      outputBinding:
        glob: $(runtime.outdir)/cams/*
    dem_data:
      type: ["null", File]
      outputBinding:
        glob: $(runtime.outdir)/dem/*

- class: CommandLineTool
  id: bench_chain
  doc: |
    GRS defaults to processor.ncpu: 8 dask threads, sized for ~10 GB RAM (plus margin) and 8 reserved
    cores; the Antflow test nodes only have ~3.8 CPU / 11 Gi, so GRS_CONFIG lowers ncpu to fit the
    reduced core reservation below, trading processing time for peak memory.
  baseCommand: "grs"
  arguments: ["--odir", $(runtime.outdir)]
  hints:
    DockerRequirement:
      dockerPull: cnes/grsprocessor:v3.1.1
    ResourceRequirement:
      coresMin: 1
      coresMax: 2
      ramMin: 4000
      ramMax: 8000
  requirements:
    NetworkAccess:
      networkAccess: true
    ToolTimeLimit:
      timelimit: 43200
    InitialWorkDirRequirement:
      listing:
        - entryname: grs_config.yml
          entry: |
            processor:
              ncpu: 2
    EnvVarRequirement:
      envDef:
        GRS_CONFIG: $(runtime.outdir)/grs_config.yml
        GRS_DATA_ROOT: $(runtime.outdir)/.grsdata
  inputs:
    input_file:
      type: Directory
      inputBinding:
        position: 1
    cams_file:
      type: ["null", File]
      inputBinding:
        prefix: "--cams_file"
        position: 2
    resolution:
      type: ["null", int]
      inputBinding:
        prefix: "--resolution"
        position: 3
    no_clobber:
      type: boolean
      inputBinding:
        prefix: "--no_clobber"
        position: 4
    dem_file:
      type: ["null", File]
      inputBinding:
        prefix: "--dem_file"
        position: 5
  outputs:
    product:
      # grs writes <odir>/<name>/<name>.zarr (+ log files), <name> being the L1C name with L1C
      # replaced by L2AGRS (run.set_ofile): no NetCDF file, so the former *.nc glob captured nothing
      type: Directory[]
      outputBinding:
        glob: $(runtime.outdir)/*L2AGRS*
