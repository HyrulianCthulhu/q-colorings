# run_all.jl
println("Iniciando suite completa de Análisis Numérico: q-coloreos de grafos")
println("Autores: Gabriel Santiago Gómez Fajardo & César Augusto Peralta Guzmán\n")

include("PrecisionExperiments.jl")
main_precision()

include("LinearRegressionAnalysis.jl")
main_regression()

println("\n=========================================================================")
println(" EJECUCIÓN FINALIZADA CON ÉXITO :)")
println("=========================================================================")
