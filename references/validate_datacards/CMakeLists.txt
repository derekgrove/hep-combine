# Builds CombineHarvester's CombineTools library, unmodified, outside CMSSW, with the reflex dictionary that
# its ch.py loads through cppyy. Used only as a reference for ValidateDatacards.py.
cmake_minimum_required(VERSION 3.20)
project(ch_reference CXX)
set(CH_PARENT "" CACHE PATH "the directory that holds the CombineHarvester checkout")
set(ENV_PREFIX "" CACHE PATH "the prefix with ROOT, Boost and Combine")
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(ROOT REQUIRED COMPONENTS Core RIO Hist Graf Gpad Tree Matrix MathCore RooFitCore RooFit RooStats HistFactory)
find_package(Boost REQUIRED COMPONENTS program_options filesystem regex)
find_package(ZLIB REQUIRED)
set(CH ${CH_PARENT}/CombineHarvester/CombineTools)
file(GLOB CH_SRC ${CH}/src/*.cc)
set(DICT ${CMAKE_CURRENT_BINARY_DIR}/CombineHarvesterCombineTools_xr.cxx)
add_custom_command(
  OUTPUT ${DICT}
  COMMAND ${ENV_PREFIX}/bin/genreflex ${CH}/src/classes.h -s ${CH}/src/classes_def.xml -o ${DICT}
          --rootmap=${CMAKE_CURRENT_BINARY_DIR}/libCombineHarvesterCombineTools.rootmap
          --rootmap-lib=libCombineHarvesterCombineTools -I${CH_PARENT} -I${ENV_PREFIX}/include
          -D_LIBCPP_ENABLE_CXX20_REMOVED_TYPE_TRAITS
  DEPENDS ${CH}/src/classes.h ${CH}/src/classes_def.xml
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
add_library(CombineHarvesterCombineTools SHARED ${CH_SRC} ${DICT})
# libc++ drops std::result_of in C++20 (the standard ROOT was built with); CombineHarvester.h uses it.
target_compile_definitions(CombineHarvesterCombineTools PRIVATE _LIBCPP_ENABLE_CXX20_REMOVED_TYPE_TRAITS)
target_include_directories(CombineHarvesterCombineTools PRIVATE ${CH_PARENT} ${ENV_PREFIX}/include ${ROOT_INCLUDE_DIRS})
target_link_libraries(CombineHarvesterCombineTools PRIVATE
  ROOT::Core ROOT::RIO ROOT::Hist ROOT::Graf ROOT::Gpad ROOT::Tree ROOT::Matrix ROOT::MathCore
  ROOT::RooFitCore ROOT::RooFit ROOT::RooStats ROOT::HistFactory
  Boost::program_options Boost::filesystem Boost::regex ZLIB::ZLIB
  ${ENV_PREFIX}/lib/libHiggsAnalysisCombinedLimit.dylib)
# The bundled strict_fstream.hpp takes strerror_r for the GNU one unless _POSIX_C_SOURCE says otherwise; macOS has
# the XSI one. _DARWIN_C_SOURCE keeps the rest of the system headers as they are. Only an error message uses it.
set_source_files_properties(${CH}/src/CombineHarvester_Datacards.cc PROPERTIES
  COMPILE_DEFINITIONS "_POSIX_C_SOURCE=200112L;_DARWIN_C_SOURCE")
