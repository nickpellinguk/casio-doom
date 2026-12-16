; c64load.s: rebuilds the player's REU image from the disk's streams (see c64disk.py), then loads and
; starts the player. Each stream is one exomizer file, decrunched through a 16 KB window as it is read.
; The REU address of every list is in the frame table, which comes from the disk with the rest.
; Passes: table; code (T to REU scratch, then V: the code lists, frame modes, sprite blocks);
; sprites (P: the X lists); colours (C); screens (S: F and S lists, then S again for frames 0 and 1).
        .include "loader.inc"
        .import gen, init_decruncher, get_decrunched_byte
        .export get_crunched_byte, buffer_start_hi, buffer_len_hi
        .import __CODE_LOAD__, __CODE_RUN__, __CODE_SIZE__
buffer_start_hi = WINHI
buffer_len_hi   = WINLEN

REU     = $DF00
SETNAM  = $FFBD
SETLFS  = $FFBA
OPEN    = $FFC0
CLOSE   = $FFC3
CHKIN   = $FFC6
CLRCHN  = $FFCC
CHRIN   = $FFCF
LOAD    = $FFD5
gsp     = $E0                       ; c64gen's
gop     = $E2
gorg    = $E4
gbank   = $E6
SCREEN  = $0400                     ; progress: pass and frame

TABLE   = $6C00                     ; kept throughout
MODE    = $7600
REV1    = $7700
REV2    = $7800
OPSL    = $7900                     ; each op's data in RAM
OPSH    = $7A00
HDR     = $7B00                     ; the list's count and ops
TBUF    = $7E00                     ; code pass
SCRIPT  = $0800
CODEOUT = $0C00
BLOCKS  = $1800                     ; code and sprite passes
TMP     = $3100                     ; sprite pass
AREA0   = $3400
AREA1   = $5000
CR      = $0800                     ; colour pass
COPS    = $0C00
BUF0    = $0800                     ; screen pass
BUF1    = $2C00
SOPS    = $5000
MASK    = $6000

        .zeropage
g:      .res 1
ptr:    .res 2                      ; transfer: C64 address
cnt:    .res 2                      ; and length
n:      .res 1                      ; ops in HDR
hp:     .res 2                      ; the next op in HDR
ioen:   .res 1                      ; ops into $D000-$DFFF are flagged
db:     .res 2                      ; dest of offset 0
sb:     .res 2                      ; data of offset 0
ro:     .res 2                      ; a run: offset
rl:     .res 2                      ; and length
tp:     .res 2                      ; the frame's table entry
t0:     .res 2
t1:     .res 2
t2:     .res 2
bp:     .res 2                      ; sprite blocks
multi:  .res 1
tpos:   .res 3                      ; T in the REU
act:    .res 1                      ; a changed run is open
since:  .res 1                      ; unchanged bytes since its last change
rs:     .res 2                      ; its start
re:     .res 2                      ; and end
i:      .res 2                      ; byte index
pc:     .res 2                      ; cur + i
pp:     .res 2                      ; prv + i
pz:     .res 1                      ; no previous frame: zeros
diff:   .res 1                      ; make a list of changes (else a full one)
ax2:    .res 1
opp:    .res 2                      ; the stream's runs
opn:    .res 2                      ; runs left
rleft:  .res 1                      ; bytes left in the run
nst:    .res 2                      ; the next run's start
mflag:  .res 1                      ; the cell is mirrored
md:     .res 2                      ; back to its partner
cx:     .res 1
cy:     .res 1
rr:     .res 1
rev:    .res 2
again:  .res 1
crv:    .res 1
cur:    .res 2
prv:    .res 2
bank:   .res 2
mrow:   .res 2
sx:     .res 1
sy:     .res 1
roff:   .res 2                      ; changed runs' offset
ln:     .res 1
rem:    .res 3                      ; bytes left in the file
r0:     .res 1
r1:     .res 1
r2:     .res 1
r3:     .res 1

        .segment "LOADADDR"
        .word $0801
        .segment "STUB"
        .word nextl, 10
        .byte $9E, "2061", 0
nextl:  .word 0
        sei                         ; $080D: the body to $C000
        lda #<__CODE_LOAD__
        sta $FB
        lda #>__CODE_LOAD__
        sta $FC
        lda #<__CODE_RUN__
        sta $FD
        lda #>__CODE_RUN__
        sta $FE
        ldx #>(__CODE_SIZE__ + 255)
        ldy #0
:       lda ($FB),y
        sta ($FD),y
        iny
        bne :-
        inc $FC
        inc $FE
        dex
        bne :-
        cli
        jmp main

        .segment "STUB"
dcode:  .incbin "drive.bin"          ; uploaded before anything uses this memory
DLEN = * - dcode

        .code
.macro  inc16 addr
        .local skip
        inc addr
        bne skip
        inc addr+1
skip:
.endmacro
.macro  set16 addr, val
        lda #<(val)
        sta addr
        lda #>(val)
        sta addr+1
.endmacro
.macro  openf name, size
        lda #<(size)
        sta rem
        lda #>(size)
        sta rem+1
        lda #^(size)
        sta rem+2
        ldx #<name
        ldy #>name
        jsr openfile
        jsr init_decruncher
.endmacro

main:   lda #$36                    ; BASIC out
        sta $01
        lda #1                      ; no cursor
        sta $CC
        jsr mkrev
        lda $D011                   ; screen off: no VIC cycles to upset the transfer
        and #$EF
        sta $D011
        lda #5                      ; the 1571 in double-sided mode
        ldx #<cmd
        ldy #>cmd
        jsr dcmd
        jsr dclose
        lda #0                      ; the drive code, 32 bytes a command
        sta t2
        sta t2+1
up1:    lda t2
        sta mwbuf+3
        clc
        lda t2+1
        adc #$05
        sta mwbuf+4
        sec
        lda #<DLEN
        sbc t2
        tax
        lda #>DLEN
        sbc t2+1
        bne :+
        cpx #32
        bcc :++
:       ldx #32
:       stx mwbuf+5
        clc
        lda #<dcode
        adc t2
        sta t0
        lda #>dcode
        adc t2+1
        sta t0+1
        ldy #0
:       lda (t0),y
        sta mwbuf+6,y
        iny
        cpy mwbuf+5
        bne :-
        txa
        clc
        adc #6
        ldx #<mwbuf
        ldy #>mwbuf
        jsr dcmd
        jsr dclose
        clc
        lda t2
        adc mwbuf+5
        sta t2
        bcc :+
        inc t2+1
:       lda t2
        cmp #<DLEN
        bne up1
        lda t2+1
        cmp #>DLEN
        bne up1

        ; ---- the frame table: to RAM, and the REU's start ----
        openf nTAB, SZTAB
        set16 t0, TABLE
:       jsr get_decrunched_byte
        ldy #0
        sta (t0),y
        inc16 t0
        lda t0+1
        cmp #>(TABLE + TABLEN)
        bne :-
        jsr closef
        lda #0
        tax
        tay
        jsr setreu
        set16 ptr, TABLE
        set16 cnt, TABLEN
        jsr stash

        ; ---- code: T to the REU's scratch, then V beside it ----
        openf nT, SZT
        lda #<TSCR
        ldx #>TSCR
        ldy #^TSCR
        jsr setreu
        set16 t1, TLEN
tb1:    lda #0
        sta t2
tb2:    jsr get_decrunched_byte
        ldx t2
        sta TBUF,x
        inc t2
        lda t1
        bne :+
        dec t1+1
:       dec t1
        lda t1
        ora t1+1
        beq :+
        lda t2
        bne tb2
:       set16 ptr, TBUF
        lda t2
        sta cnt
        lda #0
        sta cnt+1
        lda t2
        bne :+
        inc cnt+1                   ; 256
:       jsr stash
        lda t1
        ora t1+1
        bne tb1
        jsr closef

        openf nV, SZV
        lda #<TSCR
        sta tpos
        lda #>TSCR
        sta tpos+1
        lda #^TSCR
        sta tpos+2
        set16 bp, BLOCKS
        lda #0
        sta g
        sta ioen
bfr:    lda #11                     ; 'K'
        jsr showg
        lda tpos
        ldx tpos+1
        ldy tpos+2
        jsr setreu
        set16 ptr, TBUF
        set16 cnt, 512
        jsr fetch
        set16 t0, TBUF
        set16 t1, SCRIPT
        lda #0
        sta multi
bsc:    ldy #0                      ; a token
        lda (t0),y
        sta (t1),y
        inc16 t0
        inc16 t1
        cmp #$42
        beq bend
        sta t2
        jsr get_decrunched_byte     ; its value
        ldy #0
        sta (t1),y
        inc16 t1
        ldx t2
        cpx #$30
        bcc bnot
        cpx #$40
        bcs bsc
        sta (bp),y                  ; a sprite pointer: the block
        inc16 bp
        jmp bsc
bnot:   cpx #$16
        bne bsc
        cmp #$D8
        bne bsc
        lda #1
        sta multi
        jmp bsc
bend:   ldy #0
        tya
        sta (bp),y
        inc16 bp
        ldx g
        lda multi
        sta MODE,x
        sec                         ; tpos += what this frame used
        lda t0
        sbc #<TBUF
        sta t2
        lda t0+1
        sbc #>TBUF
        sta t2+1
        clc
        lda tpos
        adc t2
        sta tpos
        lda tpos+1
        adc t2+1
        sta tpos+1
        lda tpos+2
        adc #0
        sta tpos+2
        set16 gsp, SCRIPT
        set16 gop, CODEOUT
        lda g
        and #3
        tax
        lda cblo,x
        sta gorg
        sta db
        lda cbhi,x
        sta gorg+1
        sta db+1
        lda g
        lsr
        lda #$43
        bcc :+
        lda #$C3
:       sta gbank
        jsr gen
        jsr hreset
        sec
        lda gop
        sbc #<CODEOUT
        sta rl
        lda gop+1
        sbc #>CODEOUT
        sta rl+1
        set16 sb, CODEOUT
        lda #0
        sta ro
        sta ro+1
        jsr addrun
        lda #13
        jsr emit
        inc g
        lda g
        cmp #NFRAMES
        beq :+
        jmp bfr
:       jsr closef

        ; ---- sprites: each block written, against the bank's area ----
        set16 t0, AREA0
        ldx #$38
        jsr zero
        openf nP, SZP
        set16 bp, BLOCKS
        lda #0
        sta g
        lda #1
        sta ioen
cfr:    lda #24                     ; 'X'
        jsr showg
        jsr hreset
        lda g
        lsr
        bcs :+
        set16 sb, AREA0
        set16 db, $4400
        jmp cbl
:       set16 sb, AREA1
        set16 db, $C400
cbl:    ldy #0
        lda (bp),y
        bne :+
        jmp cdone
:       inc16 bp
        sec
        sbc #16
        sta t2
        lda #0
        sta t2+1
        ldx #6
:       asl t2
        rol t2+1
        dex
        bne :-
        clc
        lda sb
        adc t2
        sta t0
        lda sb+1
        adc t2+1
        sta t0+1
        lda #0                      ; the shape, column by column
        sta cx
csh1:   lda cx
        sta rr
        lda #21
        sta cy
csh2:   jsr get_decrunched_byte
        ldx rr
        sta TMP,x
        lda rr
        clc
        adc #3
        sta rr
        dec cy
        bne csh2
        inc cx
        lda cx
        cmp #3
        bne csh1
        lda #0
        sta TMP+63
        lda g
        cmp #2
        bcc ccopy
        lda t2
        sta roff
        lda t2+1
        sta roff+1
        jsr bdiff
ccopy:  ldy #63
:       lda TMP,y
        sta (t0),y
        dey
        bpl :-
        jmp cbl
cdone:  inc16 bp
        lda g
        cmp #2
        bcs cem
        lda #0                      ; first time round: the whole area
        sta ro
        sta ro+1
        set16 rl, $0C00
        jsr addrun
        set16 rl, $1000             ; (ro is $0C00)
        jsr addrun
cem:    lda #3
        jsr emit
        inc g
        lda g
        cmp #NFRAMES
        beq :+
        jmp cfr
:       jsr closef

        ; ---- colours: multicolour frames, against the frame before ----
        openf nC, SZC
        lda #0
        sta g
        sta crv
        sta ioen
efr:    ldx g
        lda MODE,x
        bne :+
        sta crv
        jmp enext
:       lda #3                      ; 'C'
        jsr showg
        lda crv
        bne :+
        set16 t0, CR
        ldx #4
        jsr zero
:       jsr get_decrunched_byte
        sta opn
        jsr get_decrunched_byte
        sta opn+1
        set16 t0, COPS
        jsr readops
        set16 opp, COPS
        jsr nextop
        jsr hreset
        set16 roff, 0
        set16 db, $D800
        set16 sb, CR
        set16 pc, CR
        lda #0
        sta i
        sta i+1
        sta act
        sta rleft
eloop:  jsr sbyte
        bcs :+
        ldy #0
        lda (pc),y
:       ldy #0
        ldx crv
        beq echg
        cmp (pc),y
        beq esame
echg:   sta (pc),y
        jsr dchg
        jmp enx
esame:  jsr dsame
enx:    inc16 pc
        inc16 i
        lda i
        cmp #<1000
        bne eloop
        lda i+1
        cmp #>1000
        bne eloop
        jsr dflush
        lda #6
        jsr emit
        lda #1
        sta crv
enext:  inc g
        lda g
        cmp #NFRAMES
        beq :+
        jmp efr
:       jsr closef

        ; ---- screens: frame g from g-1 into the buffer of g-2, listing what changed ----
passd:  openf nS, SZS
        lda #0
        sta g
        sta again
        sta ioen
dfr:    lda #19                     ; 'S'
        jsr showg
        lda g
        lsr
        bcs :+
        set16 cur, BUF0
        set16 prv, BUF1
        set16 bank, $4000
        jmp :++
:       set16 cur, BUF1
        set16 prv, BUF0
        set16 bank, $C000
:       lda #0
        sta pz
        lda g
        bne :+
        inc pz
:       lda #1
        sta diff
        lda again
        bne :+
        lda g
        cmp #2
        bcs :+
        dec diff
:       jsr get_decrunched_byte
        sta ax2
        tax                         ; (the decruncher leaves the flags anyhow)
        beq dnom
        set16 t0, MASK
        set16 t1, 125
        jsr readn
dnom:   jsr get_decrunched_byte
        sta opn
        jsr get_decrunched_byte
        sta opn+1
        set16 t0, SOPS
        jsr readops
        set16 opp, SOPS
        jsr nextop
        set16 rev, REV1
        ldx g
        lda MODE,x
        beq :+
        set16 rev, REV2
:       jsr hreset
        lda #0
        sta act
        sta rleft
        sta i
        sta i+1
        lda cur
        sta pc
        sta sb
        lda cur+1
        sta pc+1
        sta sb+1
        lda prv
        sta pp
        lda prv+1
        sta pp+1
        clc
        lda bank
        sta db
        lda bank+1
        adc #$20
        sta db+1
        ; bitmap: 25 rows of 40 cells of 8 bytes
        lda #0
        sta cy
        set16 mrow, MASK
dby:    lda #0
        sta cx
dbx:    jsr mcell
        lda mflag                   ; fast: a cell with no stream bytes, not mirrored, as two frames back
        ora pz
        ora rleft
        bne dbslow
        lda diff
        beq dbslow
        sec
        lda nst
        sbc i
        tax
        lda nst+1
        sbc i+1
        bne :+
        cpx #8
        bcc dbslow
:       ldy #7
:       lda (pp),y
        cmp (pc),y
        bne dbslow
        dey
        bpl :-
        lda since
        clc
        adc #8
        bcc :+
        lda #$FF
:       sta since
        clc
        lda pc
        adc #8
        sta pc
        bcc :+
        inc pc+1
:       clc
        lda pp
        adc #8
        sta pp
        bcc :+
        inc pp+1
:       clc
        lda i
        adc #8
        sta i
        bcc dbnext
        inc i+1
        jmp dbnext
dbslow: lda mflag
        beq :+
        ldx #3
mx8:    asl md
        rol md+1
        dex
        bne mx8
:       lda #8
        sta rr
dbr:    jsr sbytes
        ldx mflag
        beq :+
        sec
        lda pc
        sbc md
        sta t0
        lda pc+1
        sbc md+1
        sta t0+1
        ldy #0
        lda (t0),y
        tay
        lda (rev),y
:       jsr dput
        dec rr
        bne dbr
dbnext: inc cx
        lda cx
        cmp #40
        beq :+
        jmp dbx
:       jsr nextrow
        beq :+
        jmp dby
:       lda diff
        beq :+
        jsr dflush
:       sec                         ; screen RAM: dest bank + (i - 8000)
        lda bank
        sbc #<8000
        sta db
        lda bank+1
        sbc #>8000
        sta db+1
        lda #0
        sta cy
        set16 mrow, MASK
dsy:    lda #0
        sta cx
dsx:    jsr mcell
        jsr sbytes
        ldx mflag
        beq :+
        sec
        lda pc
        sbc md
        sta t0
        lda pc+1
        sbc md+1
        sta t0+1
        ldy #0
        lda (t0),y
:       jsr dput
        inc cx
        lda cx
        cmp #40
        bne dsx
        jsr nextrow
        bne dsy
        lda diff
        beq dfull
        jsr dflush
        lda #0
        jsr emit
        jmp dnext
dfull:  jsr hreset                  ; frames 0 and 1, first time: in full
        clc
        lda bank
        sta db
        lda bank+1
        adc #$20
        sta db+1
        lda #0
        sta ro
        sta ro+1
        set16 rl, 8000
        jsr addrun
        sec
        lda bank
        sbc #<8000
        sta db
        lda bank+1
        sbc #>8000
        sta db+1
        set16 rl, 1000              ; (ro is 8000)
        jsr addrun
        lda #10
        jsr emit
dnext:  inc g
        lda again
        bne dag
        lda g
        cmp #NFRAMES
        beq :+
        jmp dfr
:       jsr closef                  ; round again for frames 0 and 1, against 126 and 127
        openf nS, SZS
        lda #1
        sta again
        lda #0
        sta g
        jmp dfr
dag:    lda g
        cmp #2
        beq :+
        jmp dfr
:       jsr closef

        ; ---- the player ----
passz:
        lda #<SZPLAY
        sta rem
        lda #>SZPLAY
        sta rem+1
        lda #0
        sta rem+2
        ldx #<nPLAY
        ldy #>nPLAY
        jsr openfile
        jsr get_crunched_byte       ; its load address
        sta t0
        jsr get_crunched_byte
        sta t0+1
:       lda rem
        ora rem+1
        beq :+
        jsr get_crunched_byte
        ldy #0
        sta (t0),y
        inc16 t0
        jmp :-
:       jsr closef
        sei
        jmp PSTART

cmd:    .byte "U0>M1"
nTAB:   .byte "TAB"
nT:     .byte "T", $A0, $A0
nV:     .byte "V", $A0, $A0
nP:     .byte "P", $A0, $A0
nS:     .byte "S", $A0, $A0
nC:     .byte "C", $A0, $A0
nPLAY:  .byte "PLA"
mecmd:  .byte "M-E", $00, $05
mwbuf:  .byte "M-W", 0, 0, 0
        .res 32
cblo:   .byte $00, $00, $00, $00
cbhi:   .byte $10, $1A, $24, $2E
hex:    .byte $30, $31, $32, $33, $34, $35, $36, $37, $38, $39, 1, 2, 3, 4, 5, 6
bits:   .byte $80, $40, $20, $10, $08, $04, $02, $01

; ---- files ----
openfile:                           ; name (x/y, 3 bytes) to the drive, then its code started
        stx t0
        sty t0+1
        ldy #2
:       lda (t0),y
        sta mwbuf+6,y
        dey
        bpl :-
        lda #$03                    ; fname, $0503
        sta mwbuf+3
        lda #$05
        sta mwbuf+4
        lda #3
        sta mwbuf+5
        lda #9
        ldx #<mwbuf
        ldy #>mwbuf
        jsr dcmd
        jsr dclose
        lda #5
        ldx #<mecmd
        ldy #>mecmd
        jsr dcmd                    ; (left open: closed when the drive is back)
        sei
        rts
closef: lda rem                     ; what the decruncher left
        ora rem+1
        ora rem+2
        beq :+
        jsr get_crunched_byte
        jmp closef
:       ldx #0                      ; the drive back to DOS
        ldy #8
:       dex
        bne :-
        dey
        bne :-
        jmp dclose
dcmd:   jsr SETNAM                  ; a command to the drive (a length, x/y address)
        lda #15
        ldx #8
        ldy #15
        jsr SETLFS
        jmp OPEN
dclose: lda #15
        jsr CLOSE
        sei
        rts

get_crunched_byte:                  ; the next byte of the file: keeps x, y and the flags
        php
        sei
        lda rem
        bne :++
        lda rem+1
        bne :+
        dec rem+2
:       dec rem+1
:       dec rem
        lda #$0B                    ; ATN: ask (VIC bank 0 kept)
        sta $DD00
:       bit $DD00                   ; the drive ready (CLK low)
        bvs :-
        lda #$03                    ; ATN let go: go
        sta $DD00                   ; t = 0
        bit $EA
        nop
        nop
        nop
        nop
        nop
        lda $DD00                   ; t + 17
        sta r0
        bit $EA
        nop
        nop
        nop
        lda $DD00                   ; t + 33
        sta r1
        bit $EA
        nop
        nop
        nop
        lda $DD00                   ; t + 49
        sta r2
        bit $EA
        nop
        nop
        nop
        lda $DD00                   ; t + 65
        sta r3
:       bit $DD00                   ; both let go
        bvc :-
        lda r0
        and #$C0
        lsr
        lsr
        sta r0
        lda r1
        and #$C0
        ora r0
        lsr
        lsr
        sta r0
        lda r2
        and #$C0
        ora r0
        lsr
        lsr
        sta r0
        lda r3
        and #$C0
        ora r0
        plp
        rts

; ---- the REU ----
setreu: sta REU+4
        stx REU+5
        sty REU+6
        rts
stash:  lda #$90
xfer:   pha
        lda ptr
        sta REU+2
        lda ptr+1
        sta REU+3
        lda cnt
        sta REU+7
        lda cnt+1
        sta REU+8
        lda #0
        sta REU+$0A
        pla
        sta REU+1
        rts
fetch:  lda #$91
        bne xfer

; ---- lists ----
hreset: lda #0
        sta n
        set16 hp, HDR+2
        rts
addrun:                             ; ops for the run (ro, rl): dest db + ro, data sb + ro, 127 bytes at most
        lda rl
        ora rl+1
        bne :+
        rts
:       lda rl+1
        bne :+
        lda rl
        cmp #128
        bcc :++
:       lda #127
:       sta ln
        ldy #0
        clc
        lda db
        adc ro
        sta (hp),y
        iny
        lda db+1
        adc ro+1
        sta (hp),y
        ldx ioen
        beq :+
        cmp #$D0
        bcc :+
        cmp #$E0
        bcs :+
        lda ln
        ora #$80
        bne :++
:       lda ln
:       iny
        sta (hp),y
        ldx n
        clc
        lda sb
        adc ro
        sta OPSL,x
        lda sb+1
        adc ro+1
        sta OPSH,x
        inc n
        bne :+
brkops: brk                         ; more than 255 ops
:       clc
        lda hp
        adc #3
        sta hp
        bcc :+
        inc hp+1
:       clc
        lda ro
        adc ln
        sta ro
        bcc :+
        inc ro+1
:       sec
        lda rl
        sbc ln
        sta rl
        bcs addrun
        dec rl+1
        jmp addrun

emit:                               ; the list to the REU at the frame's table field A (none there: no list)
        clc
        adc tp
        sta t0
        lda tp+1
        adc #0
        sta t0+1
        ldy #2
        lda (t0),y
        tax
        dey
        ora (t0),y
        dey
        ora (t0),y
        bne :+
        lda n
        beq em9
brktab: brk                         ; a list the table has no room for
:       ldy #1                      ; a = lo, x = mid, y = hi
        lda (t0),y
        tax
        dey
        lda (t0),y
        pha
        ldy #2
        lda (t0),y
        tay
        pla
        jsr setreu
        lda n
        sta HDR
        lda #0
        sta HDR+1
        sta cnt+1
        lda n                       ; 2 + 3n
        asl
        rol cnt+1
        clc
        adc n
        bcc :+
        inc cnt+1
:       clc
        adc #2
        sta cnt
        bcc :+
        inc cnt+1
:       set16 ptr, HDR
        jsr stash
        set16 t0, HDR+4
        ldx #0
em1:    cpx n
        beq em9
        lda OPSL,x
        sta ptr
        lda OPSH,x
        sta ptr+1
        ldy #0
        sty cnt+1
        lda (t0),y
        and #$7F
        sta cnt
        jsr stash
        clc
        lda t0
        adc #3
        sta t0
        bcc :+
        inc t0+1
:       inx
        bne em1
em9:    rts

; ---- changed runs: bytes at i, gaps of up to 4 bridged ----
dchg:   lda act
        beq dnew
        lda since
        cmp #5
        bcc dext
        jsr dflush
dnew:   lda i
        sta rs
        lda i+1
        sta rs+1
        lda #1
        sta act
dext:   clc
        lda i
        adc #1
        sta re
        lda i+1
        adc #0
        sta re+1
        lda #0
        sta since
        rts
dsame:  inc since
        bne :+
        dec since
:       rts
dflush: lda act
        beq :+
        lda #0
        sta act
        clc
        lda rs
        adc roff
        sta ro
        lda rs+1
        adc roff+1
        sta ro+1
        sec
        lda re
        sbc rs
        sta rl
        lda re+1
        sbc rs+1
        sta rl+1
        jmp addrun
:       rts

; a sprite block: TMP against (t0), offsets from t2
bdiff:  lda #0
        sta act
        sta i+1
        sta i
bd1:    ldy i
        lda TMP,y
        cmp (t0),y
        beq :+
        jsr dchg
        jmp :++
:       jsr dsame
:       inc i
        lda i
        cmp #64
        bne bd1
        jmp dflush

; ---- a stream's runs: count, then (offset, length), then the bytes ----
readops:                            ; opn * 3 bytes to (t0)
        lda opn
        sta t1
        lda opn+1
        sta t1+1
        asl t1
        rol t1+1
        clc
        lda t1
        adc opn
        sta t1
        lda t1+1
        adc opn+1
        sta t1+1
readn:                              ; t1 bytes to (t0)
ro1:    lda t1
        ora t1+1
        beq ro9
        jsr get_decrunched_byte
        ldy #0
        sta (t0),y
        inc16 t0
        lda t1
        bne :+
        dec t1+1
:       dec t1
        jmp ro1
ro9:    rts
nextop: lda opn
        ora opn+1
        bne :+
        lda #$FF
        sta nst
        sta nst+1
        rts
:       ldy #0
        lda (opp),y
        sta nst
        iny
        lda (opp),y
        sta nst+1
        rts
sbyte:                              ; the stream's byte at i (carry set) or none (clear)
        lda rleft
        bne sbin
        lda i
        cmp nst
        bne sbno
        lda i+1
        cmp nst+1
        bne sbno
        ldy #2
        lda (opp),y
        sta rleft
        clc
        lda opp
        adc #3
        sta opp
        bcc :+
        inc opp+1
:       lda opn
        bne :+
        dec opn+1
:       dec opn
        jsr nextop
sbin:   dec rleft
        jsr get_decrunched_byte
        sec
        rts
sbno:   clc
        rts
sbytes:                             ; a screen byte: the stream's, else the frame before's
        jsr sbyte
        bcs :++
        lda pz
        beq :+
        lda #0
        rts
:       ldy #0
        lda (pp),y
:       rts
dput:                               ; the new byte at i: listed if changed
        ldy #0
        ldx diff
        beq dpw
        cmp (pc),y
        beq dps
        sta (pc),y
        jsr dchg
        jmp dpi
dps:    jsr dsame
        jmp dpi
dpw:    sta (pc),y
dpi:    inc16 pc
        inc16 pp
        inc16 i
        rts
mcell:                              ; mirrored? md = 2cx + 1 - ax2 cells back
        lda #0
        sta mflag
        lda ax2
        beq mc9
        lda cx
        lsr
        lsr
        lsr
        tay
        lda (mrow),y
        sta sx
        lda cx
        and #7
        tax
        lda bits,x
        and sx
        beq mc9
        inc mflag
        lda cx
        asl
        ora #1
        sec
        sbc ax2
        sta md
        lda #0
        sta md+1
mc9:    rts
nextrow:                            ; z clear while rows remain
        clc
        lda mrow
        adc #5
        sta mrow
        bcc :+
        inc mrow+1
:       inc cy
        lda cy
        cmp #25
        rts

; ---- misc ----
showg:  sta SCREEN
        lda g
        lsr
        lsr
        lsr
        lsr
        tax
        lda hex,x
        sta SCREEN+2
        lda g
        and #15
        tax
        lda hex,x
        sta SCREEN+3
        lda g
        sta tp
        lda #0
        sta tp+1
        ldx #4
:       asl tp
        rol tp+1
        dex
        bne :-
        clc
        lda tp
        adc #<TABLE
        sta tp
        lda tp+1
        adc #>TABLE
        sta tp+1
        rts
zero:   lda #0                      ; x pages from (t0)
        tay
:       sta (t0),y
        iny
        bne :-
        inc t0+1
        dex
        bne :-
        rts
mkrev:  ldx #0                      ; bits reversed (hires); pairs reversed (multicolour)
mr1:    stx t0
        lda #0
        ldy #8
:       lsr t0
        rol
        dey
        bne :-
        sta REV1,x
        stx t0
        lda #0
        sta t1
        ldy #4
:       asl t1
        asl t1
        lda t0
        and #3
        ora t1
        sta t1
        lsr t0
        lsr t0
        dey
        bne :-
        lda t1
        sta REV2,x
        inx
        bne mr1
        rts
