; c64drive.s: the 1571's side of the fast loader, uploaded to $0500 and started with M-E for each file.
; Finds the file whose name starts with fname (3 bytes) in the directory, then sends its bytes, reading
; each next sector (DOS job queue, in the drive's interrupt) while the C64 works on this one.
; A byte: the C64 pulls ATN (asks); the drive, interrupts off and at 1 MHz, pulls CLK (ready); the C64
; lets ATN go (go: t = 0); the drive puts 2 bits at a time on DATA and CLK, 16 cycles apart, low pair
; first, inverted; then lets both go.
SER     = $1800                     ; 1 DATA out ($02), 3 CLK out ($08), 4 ATN ack, 7 ATN in
PORTA   = $1801                     ; 1571: bit 5 = 2 MHz
BUF0    = $0300                     ; job 0 ($00, track/sector $06/$07); job 1: $0400 ($01, $08/$09)

start:  jmp find
fname:  .byte 0, 0, 0               ; $0503: set with M-W
find:   lda #18
        sta $06
        lda #1
        sta $07
dsec:   ldx #0
        jsr rdwait
        ldx #0
dent:   lda BUF0+2,x                ; file type: 0 deleted
        beq dnx
        lda BUF0+5,x
        cmp fname
        bne dnx
        lda BUF0+6,x
        cmp fname+1
        bne dnx
        lda BUF0+7,x
        cmp fname+2
        bne dnx
        lda BUF0+3,x
        sta $06
        lda BUF0+4,x
        sta $07
        jmp file
dnx:    txa
        clc
        adc #32
        tax
        bne dent
        lda BUF0+1
        sta $07
        lda BUF0
        sta $06
        bne dsec
        rts

file:   ldx #0                      ; the first sector, into buffer 0
        stx cur
        jsr rdwait
sect:   lda cur                     ; this sector's buffer
        clc
        adc #>BUF0
        sta ld1+2
        sta ld2+2
        sta ld3+2
        sta ld4+2
        lda #$FF                    ; its last byte, and the next sector into the other buffer
ld1:    ldx BUF0
        beq :+
        stx nxt
        lda cur
        eor #1
        asl
        tax
        lda nxt
        sta $06,x
ld2:    lda BUF0+1
        sta $07,x
        txa
        lsr
        tax
        lda #$80
        sta $00,x
        lda #$FF
        bne :++
:       stx nxt
ld3:    lda BUF0+1
:       sta last
        ldy #2
sloop:
ld4:    lda BUF0,y
        jsr sendb
        cpy last
        beq sdone
        iny
        bne sloop
sdone:  lda nxt
        beq done
        lda cur
        eor #1
        sta cur
        tax
        jsr wait
        jmp sect
done:   lda #0
        sta SER
        rts

rdwait: lda #$80                    ; read with job x, wait
        sta $00,x
wait:   lda $00,x
        bmi wait
        cmp #2
        bcs rdwait
        rts

sendb:  eor #$FF
        sty ysave
        tax
        and #3
        tay
        lda ptab,y
        sta v0
        txa
        lsr
        lsr
        tax
        and #3
        tay
        lda ptab,y
        sta v1
        txa
        lsr
        lsr
        tax
        and #3
        tay
        lda ptab,y
        sta v2
        txa
        lsr
        lsr
        tay
        lda ptab,y
        sta v3
        ldy ysave
:       bit SER                     ; the C64 asks (interrupts on: the next sector may be read meanwhile)
        bpl :-
        sei
        lda PORTA
        sta clk
        and #$DF
        sta PORTA
        lda #$18                    ; ready (CLK; ATN ack as ATN is down)
        sta SER
        lda v0
:       bit SER                     ; go
        bmi :-
        sta SER                     ; t
        lda v1
        nop
        nop
        nop
        nop
        sta SER                     ; t + 16
        lda v2
        nop
        nop
        nop
        nop
        sta SER                     ; t + 32
        lda v3
        nop
        nop
        nop
        nop
        sta SER                     ; t + 48
        lda #$00
        nop
        nop
        nop
        nop
        nop
        sta SER                     ; t + 64: both let go
        lda clk
        sta PORTA
        cli
        rts

ptab:   .byte $00, $08, $02, $0A    ; pair -> CLK (bit 0), DATA (bit 1)
cur:    .byte 0
nxt:    .byte 0
last:   .byte 0
clk:    .byte 0
ysave:  .byte 0
v0:     .byte 0
v1:     .byte 0
v2:     .byte 0
v3:     .byte 0
