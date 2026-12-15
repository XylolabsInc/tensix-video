# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

PREFIX ?= /usr/local
LIBDIR ?= $(PREFIX)/lib
INCLUDEDIR ?= $(PREFIX)/include
DATADIR ?= $(PREFIX)/share/tensixvideo

CC ?= gcc
CFLAGS ?= -O2 -Wall -Wextra -Wpedantic -std=c11
LDFLAGS ?=

VERSION = 0.2.0
SOVERSION = 0
LIB_REAL = libtensixvideo.so.$(VERSION)
LIB_SONAME = libtensixvideo.so.$(SOVERSION)
LIB_LINK = libtensixvideo.so

CPPFLAGS_INT = -Iinclude -DTENSIX_VIDEO_DEFAULT_WORKER=\"$(DATADIR)/tensix_video_worker.py\"

.PHONY: all install test clean

all: $(LIB_LINK) tensixvideo.pc

$(LIB_REAL): src/tensix_video.c include/tensix_video.h
	$(CC) $(CFLAGS) $(CPPFLAGS_INT) -fPIC -shared -Wl,-soname,$(LIB_SONAME) \
		-o $@ src/tensix_video.c $(LDFLAGS)

$(LIB_SONAME): $(LIB_REAL)
	ln -sf $(LIB_REAL) $(LIB_SONAME)

$(LIB_LINK): $(LIB_SONAME)
	ln -sf $(LIB_SONAME) $(LIB_LINK)

tensixvideo.pc: tensixvideo.pc.in
	sed 's|@PREFIX@|$(PREFIX)|g' tensixvideo.pc.in > $@

test: $(LIB_LINK) tests/test_api.c
	$(CC) $(CFLAGS) -Iinclude -o tests/test_api tests/test_api.c -L. -Wl,-rpath,. -ltensixvideo
	TENSIX_VIDEO_WORKER=$(CURDIR)/worker/tensix_video_worker.py ./tests/test_api

install: all
	install -d "$(DESTDIR)$(LIBDIR)/pkgconfig" "$(DESTDIR)$(INCLUDEDIR)" "$(DESTDIR)$(DATADIR)"
	install -m 755 $(LIB_REAL) "$(DESTDIR)$(LIBDIR)/$(LIB_REAL)"
	ln -sf $(LIB_REAL) "$(DESTDIR)$(LIBDIR)/$(LIB_SONAME)"
	ln -sf $(LIB_SONAME) "$(DESTDIR)$(LIBDIR)/$(LIB_LINK)"
	install -m 644 include/tensix_video.h "$(DESTDIR)$(INCLUDEDIR)/tensix_video.h"
	install -m 644 tensixvideo.pc "$(DESTDIR)$(LIBDIR)/pkgconfig/tensixvideo.pc"
	install -m 755 worker/tensix_video_worker.py "$(DESTDIR)$(DATADIR)/tensix_video_worker.py"

clean:
	rm -f $(LIB_REAL) $(LIB_SONAME) $(LIB_LINK) tensixvideo.pc tests/test_api
