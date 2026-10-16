CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wpedantic

spark_stub: spark_stub.cpp hma_signal.h
	$(CXX) $(CXXFLAGS) -o $@ spark_stub.cpp

clean:
	rm -f spark_stub
.PHONY: clean
